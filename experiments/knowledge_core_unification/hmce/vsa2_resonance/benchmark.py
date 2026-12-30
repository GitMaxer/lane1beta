"""Matched two-seed CPU controls for independent global dimensions.

Synthetic only (separate from native.py). The complex identities have exact
same 64D and 256D training coordinates; only actually distinct fine-chart
observations can distinguish them. Simple identities have no fine observations.
"""
import argparse,json,platform,time
from pathlib import Path
import numpy as np
from .space import observation,fit,Bank,learn_metric,LocalZones
from .resonance import learn_crossview

SEEDS=(8311,8317)

def sample(r,template,mask,noise,missing,source):
    k=mask&(r.random((8,64))>=missing);a=np.clip(template+r.normal(0,noise,(8,64)),-1.,1.)
    return observation(np.where(k,a,0.),k,source)


def data(seed):
    r=np.random.default_rng(seed);rows=[];protos=[];queries=[]
    for i in range(32):
        complex_=i<16;common=r.uniform(-.75,.75,(8,64));mask=np.ones((8,64),bool)
        if not complex_:mask[4:]=False
        # Exactly shared coarse training observations for paired identities.
        seeds=r.integers(0,2**32-1,size=4)
        for variant in range(2 if complex_ else 1):
            value=common.copy()
            if complex_:value[4:]=r.uniform(-.75,.75,(4,64))
            ident=f'{i}:{variant}';tr=[]
            for g,rs in enumerate(seeds):
                f=sample(np.random.default_rng(rs),value,mask,.06,.05,f'train:{ident}:{g}');tr.append((f'{ident}:g{g}',f))
            rows.extend(tr);protos.append(fit(ident,tr))
            for regime,noise,missing in [('light',.08,.05),('noisy',.2,.35)]:
                for j in range(2):queries.append((ident,'complex' if complex_ else 'simple',regime,sample(r,value,mask,noise,missing,f'held:{ident}:{regime}:{j}')))
    for j in range(24):
        queries.append((None,'ood','ood',sample(r,r.uniform(-1,1,(8,64)),np.ones((8,64),bool),.08,.15,f'ood:{j}')))
    return rows,protos,queries


def eval_bank(bank,queries):
    out={}
    for mode in ('64','256','512','adaptive'):
        start=time.perf_counter();v={}
        for target,kind,reg,s in queries:
            key=kind+':'+reg;x=v.setdefault(key,dict(n=0,correct=0,wrong=0,abstain=0,top1=0,width512=0,coarse=0,fine=0));route=bank.route(s,mode)
            x['n']+=1;x['correct']+=int(target is not None and route.candidate==target);x['wrong']+=int(route.candidate is not None and route.candidate!=target);x['abstain']+=int(route.candidate is None);x['top1']+=int(target is not None and bool(route.hits) and route.hits[0][0]==target);x['width512']+=int(route.width==512);x['coarse']+=route.coarse_count;x['fine']+=route.fine_count
        out[mode]=dict(regimes=v,seconds=time.perf_counter()-start)
    return out


def feedback(seed):
    r=np.random.default_rng(seed+100);rows=[];held=[]
    for i in range(256):
        x=r.uniform(-1,1,(8,64));x[0]=.6*np.roll(x[4],1)+.3*x[2]+.1*np.roll(x[5],-2)
        s=observation(x,np.ones((8,64),bool),f'crossview:{i}')
        (rows if i<192 else held).append((f'group:{i}',s))
    model=learn_crossview(rows,alpha=1.);res={}
    for w in (256,512):
        errs=[];zero=[];shuffled=[];unchanged=True;known=0;edits=0
        for i,(_,s) in enumerate(held):
            # Hide the base at query; only compare afterward against measured target.
            k=s.known.copy();k[0]=False;x=s.values.copy();x[0]=0;q=observation(x,k,f'blind:{i}');old=q.sha
            out=model.project(q,w);known+=int(out.known.sum());edits+=int(np.count_nonzero(out.delta));unchanged &= q.sha==old
            truth=s.values[0];errs.extend(abs(out.proposal-truth));zero.extend(abs(truth))
            wrong=held[(i+7)%len(held)][1];z=observation(np.vstack([np.zeros((1,64)),wrong.values[1:]]),k,f'shuffled:{i}')
            shuffled.extend(abs(model.project(z,w).proposal-truth))
        res[str(w)]=dict(held_groups=len(held),coordinates=len(errs),proposal_mae=float(np.mean(errs)),zero_mae=float(np.mean(zero)),shuffled_mae=float(np.mean(shuffled)),proposal_known=known,unobserved_base_edits=edits,base_unchanged=bool(unchanged))
    return res


def run(seed):
    rows,protos,queries=data(seed);metric=learn_metric(rows,vertices=5)
    roundtrip=0.;rank={}
    for w in (64,256,512):
        # Exactly independent coordinate perturbations; this is algebraic
        # expressivity, not measured rank of a trained organism.
        rank[str(w)]=int(np.linalg.matrix_rank(.5*np.eye(w)))
    for _,q in rows[:16]:
        z=LocalZones.from_state(q,5);c,k=metric.encode(z);roundtrip=max(roundtrip,float(np.max(abs(metric.decode(c,k).occupancy-z.occupancy))))
    return dict(seed=seed,bank_size=len(protos),group_fit_count=len(rows),constructed_global_rank=rank,local_transform_roundtrip_max=roundtrip,metric_pin=metric.version,metric_category_support=int((metric.support>=4).sum()),fixed=eval_bank(Bank(protos),queries),adaptive_metric=eval_bank(Bank(protos,metric),queries),blind_feedback=feedback(seed))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[run(seed) for seed in SEEDS];a.out.write_text(json.dumps(dict(scope='synthetic global-space CPU control, not Flat native',python=platform.python_version(),numpy=np.__version__,seeds=SEEDS,results=rows),indent=2,sort_keys=True)+'\n')
    for r in rows:
        print(r['seed'],'ranks',r['constructed_global_rank'],'blind',r['blind_feedback'])
        for name in ('fixed','adaptive_metric'):
            for mode,v in r[name].items():print(name,mode,{k:(x['correct'],x['wrong'],x['abstain'],x['n']) for k,x in v['regimes'].items()})

if __name__=='__main__':main()
