import numpy as np
from tools.probes.deep_research.native_scope_signed_intent import fit_signed_scope_intent,locate_signed_scope
from tools.probes.deep_research.native_role_context_guard import fit_context_guard
from tools.probes.deep_research.native_contextual_role import fit_role_anchors,_fingerprints

def seq(*v):return np.eye(64,dtype=np.float32)[list(v)]
def form(prefix):return [seq(*prefix,1,2,i,3) for i in [7,8,9]]
def setup():
    pos=[form([10]),form([10,11])]
    neg=[form([20]),form([20,21])]
    intent=fit_signed_scope_intent(pos,neg)
    rela=[seq(1,2,i,3) for i in [7,8,9]]
    guard=fit_context_guard(rela,[seq(5,2,i,3) for i in [7,8,9]])
    role=fit_role_anchors([rela],2)
    return intent,guard,role,_fingerprints(seq(3))

def test_unknown_candidate_not_treated_as_negative():
    intent,guard,role,b=setup()
    # unsupported command 30 still has genuine relation role
    v=seq(30,1,2,31,3,10,1,2,32,3)
    p,r=locate_signed_scope(v,role,guard,b,intent)
    assert p is None and r["status"]=="ambiguous" and len(r["unresolved"])==1

def test_observed_negative_scope_excluded_but_two_positives_ambiguous():
    intent,guard,role,b=setup()
    v=seq(20,1,2,31,3,10,1,2,32,3)
    assert locate_signed_scope(v,role,guard,b,intent)[0]==8
    v=seq(10,1,2,31,3,10,1,2,32,3)
    assert locate_signed_scope(v,role,guard,b,intent)[0] is None
