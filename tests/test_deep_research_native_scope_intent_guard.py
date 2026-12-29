import numpy as np
from tools.probes.deep_research.native_scope_intent_guard import fit_scope_intent,intent_admitted
from tools.probes.deep_research.native_role_context_guard import fit_context_guard
from tools.probes.deep_research.native_role_clause_scope import locate_scoped_role
from tools.probes.deep_research.native_contextual_role import _fingerprints,fit_role_anchors

def seq(*v):return np.eye(64,dtype=np.float32)[list(v)]
def form(prefix):return [seq(*prefix,1,2,i,3) for i in [7,8,9]]

def test_prefix_contrast_not_relation_word_only():
    positives=[form([10,11]),form([10,11,12]),form([20]),form([20,13])]
    negatives=[seq(10,14,11,1,2,i,3) for i in [7,8,9]]+[seq(30,1,2,i,3) for i in [7,8,9]]
    guard=fit_scope_intent(positives,negatives)
    assert len(guard.covered_forms)==4
    assert intent_admitted(seq(10,11,1,2,33,3),guard)[0]
    assert not intent_admitted(seq(10,14,11,1,2,33,3),guard)[0]
    assert not intent_admitted(seq(30,1,2,33,3),guard)[0]
    assert not intent_admitted(seq(31,1,2,33,3),guard)[0]

def test_scope_prefix_gate_holds_back_ignore_clause_with_same_role_markers():
    positives=[form([10]),form([10,11])]
    negatives=[seq(30,1,2,i,3) for i in [7,8,9]]
    intent=fit_scope_intent(positives,negatives)
    # The relation guard only sees token 1 vs unrelated input token 5.
    context=fit_context_guard([seq(1,2,i,3) for i in [7,8,9]],[seq(5,2,i,3) for i in [7,8,9]])
    role=fit_role_anchors([[seq(1,2,i,3) for i in [7,8,9]]],2)
    boundary=_fingerprints(seq(3))
    v=seq(30,1,2,33,3,5,2,34,3)
    assert locate_scoped_role(v,role,context,boundary)[0]==3
    assert locate_scoped_role(v,role,context,boundary,intent_guard=intent)[0] is None
