import numpy as np,pytest
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y565.test_learn import frame
from experiments.knowledge_core_unification.yellow.y582.phase import *
def test_two_phase_forecast_after_actual_labels_only():
 a=[frame(i+1,5 if i%2==0 else 10) for i in range(32)]
 iid=evaluate('a'*64,a,'iid',F(1));m=evaluate('a'*64,a,'markov',F(1));assert m['nll']<iid['nll'] and not m['physical_authority']
def test_stale_future_or_speculative_refuse():
 s=State('a'*64,2,'phase',F(7,8));p=s.predict()
 for owner,f,kind in [('b'*64,frame(2,1),'committed_stock'),('a'*64,frame(3,1),'committed_stock'),('a'*64,frame(2,1),'preview')]:
  with pytest.raises(ValueError):s.observe(owner,f,p,kind=kind)
 s.observe('a'*64,frame(2,1),p,kind='committed_stock')
 with pytest.raises(ValueError):s.observe('a'*64,frame(3,2),p,kind='committed_stock')
def test_exact_positive_represented_probability():
 s=State('b'*64,1,'second',F(31,32))
 for i,k in enumerate([0,5,10,5,0,9,6]):
  p=s.predict();assert sum(p['units'])==Q and min(p['units'])>0;s.observe(s.owner,frame(i+1,k),p,kind='committed_stock')
 assert s.updates==7
