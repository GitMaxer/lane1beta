import numpy as np
import pytest
from dataclasses import replace
if __package__:
 from .preference import PhysicalScore,Preference,assess,feature,GAINS
else:
 from preference import PhysicalScore,Preference,assess,feature,GAINS

def s(e=1e-5,atp=.95,ado=.05,full=True):return PhysicalScore(e,atp,ado,.1,full)
def pair(a,b,sa=None,sb=None,**kw):return assess('fit','pair',a,b,sa or s(.5),sb or s(.5),matched=kw.get('matched',True),distinct=kw.get('distinct',True))

def test_material_quality_vs_valid_route_and_shams_not_reward():
 r=pair(s(1e-5),s(8e-5));assert r.informative and r.preference==1
 assert pair(s(1e-5),s(1.1e-5)).preference==0 # even very wrong shams do NOT teach preference
 assert pair(s(8e-5),s(1e-5)).preference==-1

def test_chemistry_cost_not_spikes_or_quality_regression():
 r=pair(s(atp=.951),s(atp=.95));assert r.informative and r.preference==1
 assert not pair(s(e=.001,atp=.98),s()).informative # quality cannot be traded for energy unless actual winner satisfies guard
 assert not pair(s(),s(atp=.94999)).informative

def test_gate_refuses_missing_controls_and_no_realized_contrast():
 assert not pair(s(),s(.5),matched=False).informative
 assert not pair(s(),s(.5),distinct=False).informative
 assert not pair(s(),s(.5,full=False)).informative
 assert not pair(s(),s(.5),sa=s()).informative

def test_independent_fit_update_frozen_held_and_replay():
 p=Preference(['fit'],['held']);f=np.zeros((64,4));f[8,0]=1;before=f.tobytes();x=feature(f,[.9,.8],[.1,.2]);pin=p.pin
 assert p.predict(x)[0]==0
 r=pair(s(1e-5),s(8e-5));p.update(r,x);assert p.pin!=pin and p.updates==1 and p.predict(x)[0]==1 and f.tobytes()==before
 with pytest.raises(ValueError):p.update(r,x)
 with pytest.raises(ValueError):p.update(replace(r,source='held',pair_pin='other'),x)
 frozen=p.freeze();assert p.predict(x)[0]==1 and p.pin==frozen
 with pytest.raises(ValueError):p.update(replace(r,pair_pin='new'),x)

def test_zero_preference_no_weight_update_and_disjoint_sources():
 p=Preference(['fit'],['held']);x=feature(np.ones((64,4)),[.9,.9],[.1,.1]);b=p.pin;p.update(pair(s(),s()),x);assert p.pin==b and p.updates==0 and p.predict(x)[0]==0
 with pytest.raises(ValueError):Preference(['same'],['same'])
 assert max(GAINS[0])/min(GAINS[0])==4 and all(abs(sum(g)-1)<1e-12 for g in GAINS)
