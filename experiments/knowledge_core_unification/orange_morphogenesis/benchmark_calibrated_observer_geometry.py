"""M394 independent lifecycle qualification on actual HAPT source policies.
Reproduce M393's prior empirical result; not a new held-disjoint experiment.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs,loss
from .conditional_observer_geometry import ACTIONS,MeasuredDelta
from .calibrated_observer_geometry import CalibratedObserverGeometry
def run(row,events,users):
    seed=row['seed'];rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];order=tuple(map(int,rng.permutation(ACTIONS)));query,target=order[:3],order[3:]
    f=[obs(events,u,a)for u in fit for a in ACTIONS];c=[obs(events,u,a)for u in cal for a in ACTIONS];m=CalibratedObserverGeometry(f,c,query,target)
    assert (m.shrinkage,m.weight)==(row['shrinkage'],row['context_weight']) and abs(m.cal_loss-row['cal_loss'])<1e-12
    forecasts=[];nll=0.;correct=requests=0
    for u in held:
        s=m.start(f'participant:{u}',expected_lease=m.pin());a=m.choose(s,expected_session=s.pin())
        if a is not None:s=m.observe(s,obs(events,u,a),expected_session=s.pin(),requested_action=a);requests+=1
        r=m.predict(s,expected_session=s.pin());assert m.verify(s,r,expected_session=s.pin()) and not r.execution_permitted;forecasts.append((s,r))
        z=loss(r.probabilities,[obs(events,u,a)for a in target]);nll+=z[0];correct+=z[2]
    control=row['metrics']['cal-active']['1'];assert correct==control['correct'] and requests==control['requests'] and abs(nll/len(held)-control['nll'])<1e-12
    s0=m.start('new-observer',expected_lease=m.pin());a=m.choose(s0,expected_session=s0.pin());alias_refusal=0
    # Reuse a CAL content identity with a different name/group.
    if a is not None:
        p=c[0];alias=MeasuredDelta('renamed-measurement','new-observer',a,p.content,p.values)
        try:m.observe(s0,alias,expected_session=s0.pin(),requested_action=a)
        except ValueError:alias_refusal+=1
        else:raise AssertionError
    base=m._model;before=[base.predict(s.base,expected_session=s.base.pin())for s,r in forecasts]
    m.withdraw_cal(c[0].source,expected_lease=m.pin(),expected_source=c[0].pin())
    for i,(s,r)in enumerate(forecasts):
        assert not m.verify(s,r,expected_session=s.pin()) and np.array_equal(before[i],base.predict(s.base,expected_session=s.base.pin()))
    return dict(seed=seed,policy_exact=True,held_forecasts_exact=len(forecasts),cal_withdraw_refused=len(forecasts),fit_base_exact=len(forecasts),cal_alias_refused=alias_refusal,requests=requests,nll=nll/len(held),correct=correct)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');prior=json.loads(a.prior.read_text());panels=[run(row,events,users)for row in prior['panels']]
    print({k:sum(r[k]for r in panels)for k in ('policy_exact','held_forecasts_exact','cal_withdraw_refused','fit_base_exact','cal_alias_refused','requests')})
    a.out.write_text(json.dumps(dict(complete=True,scope='exact M393 HAPT policy/forecast reproduction, independent source identity and CAL-only withdrawal',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
