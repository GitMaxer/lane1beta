import itertools
import pytest
from tools.probes.deep_research.native_source_reject_priority import source_priority,witness_cost

def test_pre_only_order_and_never_omit_source():
    order=("a","b","c","d")
    keys=(("a",0,1),("b",0,1),("b",1,9),("c",0,1),("d",0,9))
    c=(.4,.02,0.,-.1,0.)
    r=(.1,.3,.2,.4,.01)
    assert source_priority(order,keys,c,r,eos=9,policy="weakest")==("d","b","a","c")
    assert source_priority(order,keys,c,r,eos=9,policy="coverage")==("b","d","a","c")

def test_permutations_preserve_binary_decision_full_acceptance():
    ticks={"a":3,"b":7,"c":1}
    for order in itertools.permutations(ticks):
        assert witness_cost(order,ticks,set(),protected_count=1)==dict(admitted=True,prompt=None,observed=3,censored=0,capture_ticks=11)
        assert not witness_cost(order,ticks,{"b"},protected_count=1)["admitted"]
        assert witness_cost(order,ticks,{"b"},protected_count=1)["capture_ticks"]==sum(ticks[p] for p in order[:order.index("b")+1])
    assert not witness_cost(tuple(ticks),ticks,set(),protected_count=0)["admitted"]
    with pytest.raises(ValueError):witness_cost(("a","b"),ticks,set(),protected_count=1)
    with pytest.raises(ValueError):source_priority(("a",),(("a",0,1),),(float("nan"),),(1.,),eos=9,policy="weakest")
