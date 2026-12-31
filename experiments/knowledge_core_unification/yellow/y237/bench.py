import argparse,json,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,pairs,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from ..y229.prefix import PrefixProgram
from ..y230.acquire import Candidate
from ..y230.bench import pool
from ..y236.goal import choose
from ..y236.bench import evaluate
from .balanced import choose_balanced
SEEDS=(11027,11047,11057,11059)


def revised(row,u,mat):
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(row.source.encode()).digest()[:8],'little'))
    y=act(row.x,u,mat)+rng.normal(size=len(row.x))*.025/np.sqrt(len(row.x))
    return Pair(row.context,row.role,row.group,row.source,row.revision+1,row.x,y)


def stage_pool(rng,u,role,mat,cluster,stage):
    return [Pair(p.context,p.role,f'cycle{stage}-{p.group}',f'cycle{stage}-{p.source}',0,p.x,p.y) for p in pool(rng,u,role,mat,cluster,n=96,noise=.025)]


def run():
    rows=[];corrections=[]
    for seed in SEEDS:
        for width in (256,512):
            for cluster in (False,True):
                rng=np.random.default_rng(seed+width+int(cluster)*8123);u=np.linalg.qr(rng.normal(size=(width,8)))[0];theta=learn_theta(width,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48,noise=.001));truth={};initial={};v0={}
                for role in ('A','B'):
                    r=rng.normal(size=(8,8));r*=.3/np.linalg.norm(r,2);truth[role]=np.eye(8)+r
                    initial[role]=pairs(rng,u,truth[role],'ctx',role,'initial-'+role,24,noise=.025);v0[role]=pairs(rng,u,truth[role],'ctx',role,'val0-'+role,32,noise=.025)
                truth['C']=orthogonal(rng,8);protect=pairs(rng,u,truth['C'],'other','C','other-fit',24,noise=.025);pv=pairs(rng,u,truth['C'],'other','C','other-val',32,noise=.025)
                rr=rng.normal(size=(8,8));rr*=.3/np.linalg.norm(rr,2);newA=np.eye(8)+rr
                design=[];held=[sample(rng,u) for _ in range(64)]
                for stage,primary in enumerate((('A','A','A','A'),('B','B','B','B'),('A','A','B','A')),1):
                    current={**truth,'A':newA} if stage==3 else truth
                    pp={k:stage_pool(rng,u,k,current[k],cluster,stage) for k in ('A','B')}
                    vv={k:pairs(rng,u,current[k],'ctx',k,f'v{stage}-'+k,32,noise=.025) for k in ('A','B')}
                    probes=[sample(rng,u) for _ in range(24)];protected_path=('B','B','B','B') if stage!=2 else ('A','A','A','A')
                    q=tuple((x,primary) for x in probes);prot=tuple((x,protected_path) for x in probes)+tuple((x,('A','B','A','B')) for x in probes)
                    design.append((primary,pp,vv,q,prot))
                correction_val=pairs(rng,u,newA,'ctx','A','correction-val',32,noise=.025)
                for mode in ('D_equal','goal','balanced'):
                    m=Memory(theta)
                    for k in ('A','B'):
                        for p in initial[k]:assert m.acquire(p)
                        assert m.certify('ctx',k,v0[k]).passed
                    for p in protect:assert m.acquire(p)
                    assert m.certify('other','C',pv).passed
                    oldC=m.read(held[0],'other','C');current=truth
                    for stage,(primary,pp,vv,q,prot) in enumerate(design,1):
                        if stage==3:
                            beforeB=m.read(held[0],'ctx','B');oldA=m.read(held[0],'ctx','A');oldp=PrefixProgram.compile(m,'ctx',('A','B'));old_pin=m.memory_pin('ctx','A')
                            # Capture actual old source rows: each correction reuses its own group and x.
                            old=m.active('ctx','A')
                            for row in old:assert m.revoke(row.pin);assert m.acquire(revised(row,u,newA))
                            assert m.read(held[0],'ctx','A').status=='unqualified'
                            assert oldp is None or oldp.run(held[0]).status=='stale'
                            assert m.certify('ctx','A',correction_val).passed
                            afterB=m.read(held[0],'ctx','B');new=m.read(held[0],'ctx','A');current={**truth,'A':newA}
                            assert beforeB.memory_pin==afterB.memory_pin and (beforeB.vector is None and afterB.vector is None or np.array_equal(beforeB.vector,afterB.vector));assert old_pin!=m.memory_pin('ctx','A')
                            true=act(held[0],u,newA)
                            corrections.append(dict(seed=seed,width=width,cluster=cluster,mode=mode,corrected_sources=len(old),B_exact=True,theta_exact=m.theta.pin==theta.pin,old_path_stale=True,
                                old_error=float(np.linalg.norm(oldA.vector-true)) if oldA.vector is not None else None,new_error=float(np.linalg.norm(new.vector-true)) if new.vector is not None else None))
                        cand={k:tuple(Candidate(p.source,p.group,p.x) for p in pp[k]) for k in pp};before=evaluate(m,held,primary,current,u,'ctx');fallback=False
                        try:
                            d=choose_balanced(m,'ctx',cand,q,prot) if mode=='balanced' else choose(m,'ctx',cand,q,16,mode,seed=seed+stage)
                        except ValueError:
                            # If a design trajectory itself is unqualified, no directed learning claim.
                            fallback=True;d=choose(m,'ctx',cand,tuple((x,('A',)) for x in held[:0]+[z[0] for z in q]),16,'D_equal',seed=seed+stage)
                        for k,i in d.selected:assert m.acquire(pp[k][i])
                        for k,n in d.allocation:
                            if n:m.certify('ctx',k,vv[k])
                        newC=m.read(held[0],'other','C');assert oldC.memory_pin==newC.memory_pin and np.array_equal(oldC.vector,newC.vector) and theta.pin==m.theta.pin
                        target=evaluate(m,held,primary,current,u,'ctx');other=evaluate(m,held,('B','B','B','B') if stage!=2 else ('A','A','A','A'),current,u,'ctx');general=evaluate(m,held,('A','B','A','B'),current,u,'ctx')
                        row=dict(seed=seed,width=width,cluster=cluster,mode=mode,stage=stage,primary=''.join(primary),before=before,target=target,other=other,general=general,allocation=dict(d.allocation),fallback=fallback,C_exact=True,theta_exact=True,active=sum(len(m.active('ctx',k)) for k in ('A','B')))
                        if mode=='balanced' and not fallback:row.update(target_expected_drop=1-d.target_after/d.target_before,protected_expected_drop=1-d.protected_after/d.protected_before)
                        else:row.update(target_expected_drop=1-d.predicted_after/d.prior)
                        rows.append(row)
                print(seed,width,cluster,flush=True)
    return dict(scope='three-cycle goal shift and witnessed source revision at fixed Theta; synthetic independent held outcomes',rows=rows,corrections=corrections)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
