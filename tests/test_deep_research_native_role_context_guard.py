import numpy as np
from tools.probes.deep_research.native_role_context_guard import fit_context_guard,guarded_crossform
from tools.probes.deep_research.native_contextual_role import fit_role_anchors

def seq(*v):return np.eye(64,dtype=np.float32)[list(v)]
def test_input_only_context_guard_declines_same_bracket_other_relation():
    pos=[seq(1,2,i,3,4) for i in [7,8,9]]
    negative=[seq(5,2,i,3,4) for i in [7,8,9]]
    model=fit_role_anchors([pos],2)
    guard=fit_context_guard(pos,negative)
    assert len(guard.markers)==1
    assert guarded_crossform(seq(1,2,10,3,4),model,guard)[0]==2
    p,r=guarded_crossform(seq(5,2,10,3,4),model,guard)
    assert p is None and r["status"]=="context_declined"

def test_no_discriminative_context_fails_closed():
    pos=[seq(1,2,i,3) for i in [7,8,9]]
    guard=fit_context_guard(pos,pos)
    assert not guard.markers
    model=fit_role_anchors([pos],2)
    assert guarded_crossform(seq(1,2,10,3),model,guard)[0] is None
