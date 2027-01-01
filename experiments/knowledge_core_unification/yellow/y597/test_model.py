import numpy as np
import pytest,json
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y597.model import History,Gibbs,Counts,label,run_owner,score
from experiments.knowledge_core_unification.yellow.y485.online import digest

def row(active):return dict(pre=dict(phase='awake',atp=[.9,.8,.9,.8],ado=[.1,.2,.1,.2],previous_load=[0,1,2,3],previous_ca_by_zone=[0,.1,.2,.3]),active=active)

def test_prediction_before_actual_label_and_historical_only():
    a=[row([0,1]),row([2,3]),row([0,2])];b=[row([2,3]),row([2,3]),row([0,2])]
    h=History();m=Gibbs(.3,1.);x=h.features(a[0]['pre']);p=m.predict(x);assert x.shape==(6,55) and np.allclose(p,np.ones(6)/6)
    y=label(a[0]['active']);m.advance(x,p,y);h.advance(y);assert m.predict(h.features(a[1]['pre']))[y]>1/6
    sa,*_=run_owner(a,.3,1.);sb,*_=run_owner(b,.3,1.);assert sa['gibbs'][0][:2]==sb['gibbs'][0][:2]
    # changing future labels cannot change preceding scores
    c=[*a[:2],row([1,3])];sc,*_=run_owner(c,.3,1.);assert sa['gibbs'][:2]==sc['gibbs'][:2]
    with pytest.raises(ValueError):label([0,0])

def test_markov_and_adaptation_proper_scores():
    rows=[row([0,1] if i%2==0 else [2,3]) for i in range(60)]
    s,w,c1,c2=run_owner(rows,.3,1.);assert s['markov'][-1][0]<s['uniform'][-1][0]
    f,*_=run_owner(rows,.3,1.,np.zeros(55),freeze=True);assert np.allclose([x[0] for x in f['gibbs']],np.log(6))
    assert np.isfinite(w).all() and c2.shape==(7,6)

def test_cal_lock_and_archive_potential_not_authority():
    d=Path(__file__).parent;a=json.loads((d/'cal_lock.json').read_text());s=json.loads((d/'summary.json').read_text());assert digest({k:v for k,v in a.items() if k!='seal'})==a['seal'] and s['cal']==a
    assert a['cal_seeds']==[28541,28543] and s['held_seed']==28547 and a['chosen']['eta']==.3 and a['chosen']['temp']==1.
    assert s['best_baseline']=='markov' and s['strict_diagnostic_potential'] and s['relative_held_nll_gain']>=.05 and not s['fresh_prospective'] and not s['physical_authority'] and s['additional_ticks']==0
    assert s['metrics']['gibbs']['rows']==2048 and s['metrics']['gibbs']['top1']==1670 and s['metrics']['markov']['top1']==1646
