import pytest
from experiments.knowledge_core_unification.yellow.y542.horizon import choose,key
def c(s,q=True,m=1,t=0,second=()):
 return dict(subset=s,status='qualified' if q else 'refused',cost_branch=[m,1],cost_tonic=t,second=list(second))
def test_future_can_break_current_tie():
 a=c((0,),second=[c((0,))]);b=c((1,),second=[c((0,1))]);assert choose([a,b])==(b,b['second'][0])
def test_wait_not_selected_when_same_progress():
 a=c((),m=0,second=[c((0,1))]);b=c((0,1));assert choose([a,b])==(b,None)
def test_refused_current_excluded_even_good_future():
 a=c((0,),False,second=[c((0,1))]);b=c((),m=0);assert choose([a,b])==(b,None)
def test_future_refusal_and_negatives():
 a=c((0,),second=[c((1,),False)]);assert choose([a])==(a,None)
 with pytest.raises(ValueError):key(c((0,),m=-1),None)
