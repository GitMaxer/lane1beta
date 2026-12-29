import numpy as np
from tools.probes.deep_research.native_contextual_role import _fingerprints,fit_role_anchors
from tools.probes.deep_research.native_role_context_guard import fit_context_guard
from tools.probes.deep_research.native_role_clause_scope import locate_scoped_role

def seq(*v):return np.eye(64,dtype=np.float32)[list(v)]
def setup():
    pos=[seq(1,2,i,3) for i in [7,8,9]]
    neg=[seq(5,2,i,3) for i in [7,8,9]]
    return fit_role_anchors([pos],2),fit_context_guard(pos,neg),_fingerprints(seq(3))
def test_scope_changes_correct_role_under_same_bag_clause_swap():
    m,g,b=setup()
    old=seq(1,2,10,3,5,2,11,3);new=seq(5,2,10,3,1,2,11,3)
    assert sorted(_fingerprints(old))==sorted(_fingerprints(new))
    assert locate_scoped_role(old,m,g,b)[0]==2
    assert locate_scoped_role(new,m,g,b)[0]==6
def test_two_eligible_segments_decline_without_guessing():
    m,g,b=setup();p,r=locate_scoped_role(seq(1,2,10,3,1,2,11,3),m,g,b)
    assert p is None and r["status"]=="ambiguous"
def test_no_marker_scope_declines():
    m,g,b=setup();p,r=locate_scoped_role(seq(5,2,10,3,5,2,11,3),m,g,b)
    assert p is None and r["status"]=="missing"
