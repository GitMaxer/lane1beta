from hashlib import sha256
import numpy as np
import pytest
from .source_categories import SourceCategories,ObservedGeometry

def pin(x):return sha256(str(x).encode()).hexdigest()
def obs(i,v):return ObservedGeometry(str(i),pin(i),pin("chart"),v)

def test_local_source_revision_and_retirement():
    e=np.eye(64);a=SourceCategories(pin("chart"),e[:2],.8,4)
    l=a.register("a",obs("a",e[2]));k=a.register("b",obs("b",e[3]))
    assert l.category==2 and k.category==3 and a.verify()
    before=a.centers();n=a.revise(l,obs("new",e[0]));after=a.centers()
    assert n.category==0 and 2 not in after and np.array_equal(before[3],after[3])
    with pytest.raises(ValueError):a.read(l)
    assert np.array_equal(a.read(k),e[3])
    with pytest.raises(ValueError):a.revise(n,obs("a",e[2]))
    v=a.revise(n,obs("requalified",e[2]));assert v.category==4
    a.retire(v);assert a.verify()
    with pytest.raises(ValueError):a.register("a",obs("again",e[2]))
