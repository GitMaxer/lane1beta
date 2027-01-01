import pytest
from .topology_tour import canonical_tour

def test_structure_relabel_invariant():
    a={1:0,2:1,3:1,4:2,5:4}
    rel={1:4,2:5,3:2,4:1,5:3}
    b={rel[i]:rel[j]if j else 0 for i,j in reversed(list(a.items()))}
    x,s=canonical_tour(a);y,t=canonical_tour(b)
    assert [s[i]for i in x]==[t[i]for i in y]
    with pytest.raises(ValueError):canonical_tour({1:0,2:3,3:2})
