"""Fresh actual ExperienceCore owners + independent transportation LP oracle."""
import json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,MIX,AXES
from experiments.knowledge_core_unification.purple_vsa2_experience_joint_p106.test_experience_joint import setup,acquire
from .bounds import read_bounds
from .test_bounds import oracle,events

def run():
    rows=[];ev=events(range(512));check=tuple(range(0,512,37))
    for seed in (21251,21253,21257):
        for width in (256,512):
            w,c,s,v,p,maps,cohort=setup(seed);acquire(c,s,cohort);q=w.queries['held-0'];base=c.digest()
            for path in PATHS:
                left,right=tuple(LABELS[i] for i in target(dict(zip(AXES,(MIX,MIX))),path,maps))
                for label,pairs,mass,ind in (('soft_unknown',[(MIX,MIX)],None,False),
                    ('mixed_branch',[(MIX,MIX),(P,Q)],(.3,.7),False),('soft_independent',[(MIX,MIX)],None,True)):
                    raw=alt(q,pairs,masses=mass);doc=decode(raw)
                    if ind:
                        for a in doc['alternatives']:a['dependence']='independent'
                        raw=encode(doc)
                    j=c.read_alternatives(raw,v,p,path,width=width,seed=seed)
                    a=read_bounds(c,raw,v,p,path,left,right,ev,width=width,seed=seed)
                    assert a.status=='bounded_inferred_candidate'
                    b=np.array(a.bounds)
                    np.testing.assert_allclose(b[:,0],1.-b[::-1,1],atol=2e-12,rtol=0.)
                    assert np.all(b[:,0]<=b[:,1]+1e-14)
                    err=0.;factors=dict(j.factorized)
                    cnd=read_bounds(c,raw,v,p,path,left,right,tuple(ev[i] for i in check),given_left=(0,1),width=width,seed=seed)
                    tests=0
                    for idx in check:
                        e=np.array(ev[idx]).reshape(3,3);x=y=0.
                        for br in j.source.frame.branches:
                            d=dict(br.components);pp=np.asarray(d[left]);qq=np.asarray(d[right]);known=(np.count_nonzero(pp>1e-12)<=1 or np.count_nonzero(qq>1e-12)<=1 or (br.dependence=='independent' and {left,right}<=set(factors.get(br.identity,()))))
                            lo,hi=(float(np.outer(pp,qq)[e].sum()),)*2 if known else oracle(pp,qq,e)
                            x+=br.mass*lo;y+=br.mass*hi
                        err=max(err,float(np.max(abs(b[idx]-[x,y]))));tests+=1
                    assert err<2e-12
                    rows.append(dict(seed=seed,width=width,path=path,label=label,event_count=512,lp_crosschecks=tests,max_abs_delta=err,
                                     nonpoint=int(np.count_nonzero(b[:,1]-b[:,0]>1e-10)),mean_width=float(np.mean(b[:,1]-b[:,0])),
                                     exact_joint=a.exact_joint_available,conditional_status=cnd.status))
            assert base==c.digest()
            # Actual current fact changes, old alternative no longer compatible.
            for group in ('red','blue'):
                c.revise((report('obs-held-0',group,'held-0',{AXES[0]:P,AXES[1]:MIX},2),),expected_digest=c.digest())
            dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(P,P))),PATHS[0],maps))
            blocked=read_bounds(c,alt(q,[(P,P),(Q,Q)]),v,p,PATHS[0],*dest,ev[:2],width=width,seed=seed)
            assert blocked.status=='alternative_refused' and not blocked.bounds
            print(seed,width,'PASS',flush=True)
    return dict(scope='same-owner synthetic alternatives, sharp uncertainty not factual authority',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
