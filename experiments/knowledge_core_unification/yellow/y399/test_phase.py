import numpy as np
from experiments.knowledge_core_unification.yellow.y399.phase import winner, vector
from experiments.knowledge_core_unification.yellow.y295.native import pack
import pytest

def test_winner_abstains_zero_tie_missing():
    e=np.eye(2)
    assert winner(e[0],{'a':e[0],'b':e[1]})=='a'
    assert winner([1,1],{'a':e[0],'b':e[1]}) is None
    assert winner([0,0],{'a':e[0],'b':e[1]}) is None
    assert winner(e[0],{'a':e[0],'b':[0,0]}) is None

def test_explicit_physical_lanes():
    src=np.full(128,-1,dtype=np.int32);src[:3]=[0,1,-2]
    raw=np.zeros(128,dtype=np.float32);raw[:3]=[.2,.3,.4]
    r=dict(raw=pack(raw),sources=pack(src,'<i4'),current_events=2)
    np.testing.assert_array_equal(vector(r,'mesh_current')[:3],[raw[0],raw[1],0])
    np.testing.assert_array_equal(vector(r,'mesh_recurrent')[:3],[0,0,raw[2]])
    assert vector(r,'source_tags').sum()==3
    r['current_events']=1
    with pytest.raises(ValueError):vector(r,'mesh_all')
