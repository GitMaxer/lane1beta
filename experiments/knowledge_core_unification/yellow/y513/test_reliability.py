import copy
from fractions import Fraction as F
import pytest
from experiments.knowledge_core_unification.yellow.y513.reliability import init,decide,update,mean
H=[[False,False] for _ in range(8)]
def d(s,t):return decide(s,H,[True,True],[(1,4),(1,4)],(1,1),tick=t)
def o(t,z,y):return dict(tick=t,zone=z,qualified=y,dose=(1,4),receipt_sha='a'*64)
def test_adaptive_paid_only_and_reexploration():
 s=init('adaptive',0);r=d(s,1);assert r['allow']==[True,True]
 s,e=update(s,r,[o(1,0,False),None]);assert mean(s.cells[0])==F(1,3) and mean(s.cells[4])==F(1,2)
 r=d(s,2);assert r['allow']==[False,True];s,_=update(s,r,[None,None]);assert s.cells[0].failure==1
 for t in range(3,9):s,_=update(s,d(s,t),[None,None])
 assert d(s,9)['allow']==[True,True]

def test_frozen_and_causal_lag():
 for m in ('frozen','lag'):
  s=init(m,0);s,r=update(s,d(s,1),[o(1,0,False),o(1,1,True)])
  if m=='frozen':assert mean(s.cells[0])==mean(s.cells[4])==F(1,2)
  else:assert s.cells[0].failure==0 and s.cells[4].failure==1
  assert r['events'][0]['learned_label'] is None

def test_prior_tick_dose_and_tamper():
 s=init('adaptive',0);r=d(s,1)
 with pytest.raises(ValueError):update(s,r,[o(2,0,True),None])
 bad=copy.deepcopy(r);bad['allow'][0]=False
 with pytest.raises(ValueError):update(s,bad,[None,None])
 r=decide(s,H,[True,True],[(1,4),(1,2)],(1,4),tick=1);assert r['allow']==[True,False] and abs(sum(r['weights'])-1)<1e-12
