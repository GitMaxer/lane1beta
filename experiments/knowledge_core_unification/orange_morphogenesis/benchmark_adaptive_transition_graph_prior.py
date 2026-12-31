"""M397 FIT-conditioned gradient strength; equal CAL grid, source-held.
Compare fixed annotated graph, matched coordinate permutation, diagonal.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs,loss
from .conditional_observer_geometry import ACTIONS
from .calibrated_observer_geometry import CalibratedObserverGeometry
from .transition_graph_prior import transition_prior,HAPT_EDGES
from .adaptive_transition_graph_prior import learned_strength,channel_prior,permuted_channel_prior
def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];order=tuple(map(int,rng.permutation(ACTIONS)));query,target=order[:3],order[3:]
    f=[obs(events,u,a)for u in fit for a in ACTIONS];c=[obs(events,u,a)for u in cal for a in ACTIONS]
    strength,fraction=learned_strength(f);true=channel_prior(HAPT_EDGES,strength);wrong=permuted_channel_prior(seed+397000,strength)
    assert np.allclose(np.linalg.eigvalsh(true),np.linalg.eigvalsh(wrong))
    out={}
    for mode,R in [('diagonal',None),('fixed-graph',transition_prior(HAPT_EDGES)),('learned-graph',true),('permuted-learned',wrong)]:
        m=CalibratedObserverGeometry(f,c,query,target,structural_prior=R)
        values={k:dict(nll=0.,brier=0.,correct=0,nonzero_correct=0,nonzero_total=0,targets=0,requests=0)for k in (0,1,2)};per=[]
        for u in held:
            s=m.start(f'participant:{u}',expected_lease=m.pin());y=[obs(events,u,a)for a in target];scores=[]
            for budget,r in values.items():
                if budget:
                    a=m.choose(s,expected_session=s.pin())
                    if a is not None:s=m.observe(s,obs(events,u,a),expected_session=s.pin(),requested_action=a)
                forecast=m.predict(s,expected_session=s.pin());assert m.verify(s,forecast,expected_session=s.pin())
                z=loss(forecast.probabilities,y);scores.append(z[0]);r['nll']+=z[0];r['brier']+=z[1];r['correct']+=z[2];r['nonzero_correct']+=z[3];r['nonzero_total']+=z[4];r['targets']+=18;r['requests']+=len(s.base.history)
            per.append(scores)
        for r in values.values():r['nll']/=len(held);r['brier']/=len(held)
        out[mode]=dict(shrinkage=m.shrinkage,weight=m.weight,cal_loss=m.cal_loss,metrics=values,per_held_nll=per)
    return dict(seed=seed,fit=len(fit),cal=len(cal),held=len(held),query=query,target=target,gradient_fraction=list(map(float,fraction)),strength=list(map(float,strength)),metrics=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in list(range(396101,396113))+list(range(397101,397113)):
        r=run(seed,events,users);panels.append(r);print(seed,r['strength'],[(k,v['weight'],v['metrics'][1]['nll'])for k,v in r['metrics'].items()],flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='FIT gradient-channel prior, real HAPT same CAL grid and source-held splits, spectral sham; not autonomous concept acquisition',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
