import pytest
from frame_guard import FrameGuard
from indexed import FrozenFrameIndex
from heldout import training,cases
@pytest.mark.parametrize('name,kind,p,expected',cases())
def test_heldout(name,kind,p,expected):
    g=FrameGuard()
    for i,(_,a,b) in enumerate(training()):g.observe(str(i),a,b)
    idx=FrozenFrameIndex(g);r=g.analyze(p)
    assert r['bindings']==expected and idx.analyze(p)==r and idx.verify_on(g,p,r)
