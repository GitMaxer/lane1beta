"""Fresh actual ExperienceCore conditional event panels + independent fractional LP."""
import json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,MIX,AXES
from experiments.knowledge_core_unification.purple_vsa2_experience_joint_p106.test_experience_joint import setup,acquire
from ..y251.test_bounds import events
from ..y251.bounds import envelope
from .conditional import read_conditional
from .test_conditional import oracle

def run():
    rows=[]
    for seed in (21291,21293,21297):
        rng=np.random.default_rng(seed)
        req=tuple(zip(events(rng.integers(0,512,48)),events(rng.integers(0,512,48))))+tuple(zip(events((0,511,1,16)),events((511,0,511,511))))
        for width in (256,512):
            w,c,s,v,p,maps,cohort=setup(seed);acquire(c,s,cohort);q=w.queries['held-0'];gen=c.digest()
            for path in PATHS:
                left,right=tuple(LABELS[i] for i in target(dict(zip(AXES,(MIX,MIX))),path,maps))
                for label,pairs,mass,ind in (('soft_unknown',[(MIX,MIX)],None,False),
                    ('mixed_branch',[(MIX,MIX),(P,Q)],(.3,.7),False),('soft_independent',[(MIX,MIX)],None,True)):
                    raw=alt(q,pairs,masses=mass);doc=decode(raw)
                    if ind:
                        for a in doc['alternatives']:a['dependence']='independent'
                        raw=encode(doc)
                    j=c.read_alternatives(raw,v,p,path,width=width,seed=seed)
                    a=read_conditional(c,raw,v,p,path,left,right,req,width=width,seed=seed)
                    assert a.status=='conditional_candidate';factors=dict(j.factorized);branches=[]
                    for br in j.source.frame.branches:
                        d=dict(br.components);pp=np.asarray(d[left]);qq=np.asarray(d[right])
                        known=bool(np.count_nonzero(pp>1e-12)<=1 or np.count_nonzero(qq>1e-12)<=1 or (br.dependence=='independent' and {left,right}<=set(factors.get(br.identity,()))))
                        branches.append((br.mass,pp,qq,known))
                    err=0.;unknown=0;point=0;strict_tighter=0;correct_width=[];naive_width=[]
                    for (event,given),r in zip(req,a.results,strict=True):
                        support,ans=oracle(tuple(branches),event,given)
                        err=max(err,float(np.max(abs(np.array(r.condition_mass)-support))))
                        if ans is None:
                            assert r.interval is None;unknown+=1;continue
                        assert r.status=='bounded_inferred_candidate'
                        err=max(err,float(np.max(abs(np.array(r.interval)-ans))))
                        nlo=nhi=0.;mask=(np.array(event)&np.array(given)).reshape(3,3)
                        for mass,pp,qq,known in branches:
                            lo,hi=(float(np.outer(pp,qq)[mask].sum()),)*2 if known else envelope(pp,qq,mask)
                            nlo+=mass*lo;nhi+=mass*hi
                        naive=(max(0.,nlo/support[1]),min(1.,nhi/support[0]))
                        assert naive[0]<=r.interval[0]+2e-12 and naive[1]>=r.interval[1]-2e-12
                        x=r.interval[1]-r.interval[0];y=naive[1]-naive[0]
                        correct_width.append(x);naive_width.append(y);point+=int(x<=1e-10);strict_tighter+=int(y-x>1e-10)
                    assert err<2e-11
                    rows.append(dict(seed=seed,width=width,path=path,label=label,count=len(req),vertices=a.vertex_count,
                                     refused=unknown,point=point,strict_tighter=strict_tighter,max_abs_delta=err,
                                     sharp_width=float(sum(correct_width)),naive_width=float(sum(naive_width))))
            assert c.digest()==gen
            for group in ('red','blue'):
                c.revise((report('obs-held-0',group,'held-0',{AXES[0]:P,AXES[1]:MIX},2),),expected_digest=c.digest())
            dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(P,P))),PATHS[0],maps))
            a=read_conditional(c,alt(q,[(P,P),(Q,Q)]),v,p,PATHS[0],*dest,req,width=width,seed=seed)
            assert a.status=='alternative_refused' and not a.results
            print(seed,width,'PASS',flush=True)
    return dict(scope='actual same-owner conditional event envelopes; verified fractional LP, no factual authority',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
