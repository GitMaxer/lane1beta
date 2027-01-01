import numpy as np,pytest
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import pack,unpack
from experiments.knowledge_core_unification.yellow.y565.test_learn import frame
from experiments.knowledge_core_unification.yellow.y583.learn import *
def pre(prior,t):
 sp=unpack(prior['spikes']);z={str(i):pack(sp[i]) for i in range(4)}
 return dict(route=[0,1],last_active=[t-1,t-1,t-3,t-3],previous=z)
def fakeframe(t,k):
 f=frame(t,k);f['active']=[0,1];return f
def test_both_predictions_before_current_update():
 prior=fakeframe(5,1);p=pre(prior,6);s=State('a'*64,6,'gap',F(1));q=s.predict(p,prior)
 assert q['rows'][0]['units']==q['rows'][1]['units']==32768
 f=fakeframe(6,1);assert s.observe(s.owner,f,p,prior,q,kind='committed_stock')==[1,0]
 assert s.base[1:]==(1,1) and s.hist[(1,)][1:]==(1,1)
 with pytest.raises(ValueError):s.observe(s.owner,f,p,prior,q,kind='committed_stock')
def test_pre_route_future_or_preview_refusal():
 prior=fakeframe(5,1);p=pre(prior,6);s=State('a'*64,6,'phase',F(7,8));q=s.predict(p,prior)
 with pytest.raises(ValueError):s.observe(s.owner,fakeframe(6,1),p,prior,q,kind='preview')
 with pytest.raises(ValueError):s.observe(s.owner,fakeframe(7,1),p,prior,q,kind='committed_stock')
def test_learning_recovers_conditional_support():
 # Active route always both, prior own event alternates; true next
 # event is opposite. Same-owner exact current pre state, no future.
 prior=fakeframe(1,1);groups=[]
 for t in range(2,34):
  f=fakeframe(t,2 if t%2==0 else 1);groups.append(dict(pre_route=pre(prior,t),stock=dict(frame=f)));prior=f
 m=evaluate('a'*64,[fakeframe(1,1)],groups,'gap_own',F(1));b=evaluate('a'*64,[fakeframe(1,1)],groups,'global',F(1))
 assert m['nll']<b['nll'] and m['observed']==64
