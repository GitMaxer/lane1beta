"""M396 HAPT directed topology, same CAL grid/budget and source split.
The graph is explicitly annotated, not autonomously inferred.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs,loss
from .conditional_observer_geometry import ACTIONS
from .calibrated_observer_geometry import CalibratedObserverGeometry
from .transition_graph_prior import transition_prior,permuted_prior,HAPT_EDGES

def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];order=tuple(map(int,rng.permutation(ACTIONS)));query,target=order[:3],order[3:]
    f=[obs(events,u,a)for u in fit for a in ACTIONS];c=[obs(events,u,a)for u in cal for a in ACTIONS]
    true=transition_prior(HAPT_EDGES);wrong=permuted_prior(seed+396000)
    assert np.allclose(np.linalg.eigvalsh(true),np.linalg.eigvalsh(wrong))
    out={}
    for mode,R in [('diagonal',None),('graph',true),('permuted-graph',wrong)]:
        m=CalibratedObserverGeometry(f,c,query,target,structural_prior=R)
        rows={k:dict(nll=0.,brier=0.,correct=0,nonzero_correct=0,nonzero_total=0,targets=0,requests=0)for k in (0,1,2)}
        # For diagnostic equal-request analysis, also evaluate forced one-query
        # model semantics even when a CAL gain is 0, without issuing any
        # request to the zero-policy lease (forecast exactly the prior).
        per=[]
        for u in held:
            s=m.start(f'participant:{u}',expected_lease=m.pin());y=[obs(events,u,a)for a in target];losses=[]
            for budget,r in rows.items():
                if budget:
                    a=m.choose(s,expected_session=s.pin())
                    if a is not None:s=m.observe(s,obs(events,u,a),expected_session=s.pin(),requested_action=a)
                forecast=m.predict(s,expected_session=s.pin());assert m.verify(s,forecast,expected_session=s.pin())
                z=loss(forecast.probabilities,y);losses.append(z[0])
                r['nll']+=z[0];r['brier']+=z[1];r['correct']+=z[2];r['nonzero_correct']+=z[3];r['nonzero_total']+=z[4];r['targets']+=18;r['requests']+=len(s.base.history)
            per.append(losses)
        for r in rows.values():r['nll']/=len(held);r['brier']/=len(held)
        out[mode]=dict(shrinkage=m.shrinkage,weight=m.weight,cal_loss=m.cal_loss,metrics=rows,per_held_nll=per)
    return dict(seed=seed,fit=len(fit),cal=len(cal),held=len(held),query=query,target=target,metrics=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in list(range(393101,393113))+list(range(396101,396113)):
        r=run(seed,events,users);panels.append(r);print(seed,[(k,v['weight'],v['metrics'][1]['nll'])for k,v in r['metrics'].items()],flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='explicit directed HAPT graph prior, source-held same grid and budget, permuted graph spectral control; no autonomous discovery or native semantics',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
