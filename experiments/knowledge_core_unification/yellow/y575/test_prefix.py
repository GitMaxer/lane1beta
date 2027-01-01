import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y485.online import pack
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified,conflict_bound,EOS
def r(i,t,event=True):
 return dict(id='actual',position=i,selected=t,winner=t,event=event,native_eventful=event,scores_sha='a'*64,x=pack(np.array([1.,i],dtype='f4')))
def test_multi_prefix_and_earned_eos():
 q=qualified([r(0,7),r(1,8),r(2,EOS)],(7,8),old=True)
 assert q['completed'] and len(q['observations'])==3 and q['observations'][-1]['earned_eos']
 assert q['observations'][1]['actual_prefix']==(7,)
def test_wrong_second_row_allows_teacher_but_never_wrong_prefix():
 q=qualified([r(0,7),r(1,9),r(2,EOS)],(7,8))
 assert not q['completed'] and len(q['observations'])==2
 assert q['observations'][-1]['corrective'] and q['observations'][-1]['target']==8
 with pytest.raises(ValueError):qualified([r(0,7),r(1,9),r(2,EOS)],(7,8),old=True)
def test_eventless_no_teacher_and_immediate_eos_only_first():
 q=qualified([r(0,7),r(1,8),r(2,EOS,False)],(7,8))
 assert len(q['observations'])==2 and not q['completed']
 q=qualified([r(0,EOS)],(7,8));assert q['observations'][0]['corrective'] and not q['observations'][0]['corrective_eos']
 q=qualified([r(0,7),r(1,8),r(2,8)],(7,8));assert q['observations'][-1]['corrective_eos'] and not q['observations'][-1]['earned_eos']
def test_exact_conflict_and_nonzero_lower_bound():
 W=np.zeros((2,3));X=np.array([[1.,0.],[1.,0.]])
 assert conflict_bound(W,X,[1,2],.02)['exact_conflicts']==[(0,1)]
 X[1,0]=1.01;q=conflict_bound(W,X,[1,2],.02)
 assert not q['exact_conflicts'] and abs(q['pair_diagnostic_lower']-2.82842712474619)<1e-10
