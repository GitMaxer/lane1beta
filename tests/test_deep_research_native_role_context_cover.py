import numpy as np
from tools.probes.deep_research.native_role_context_cover import fit_context_cover,covered_crossform
from tools.probes.deep_research.native_contextual_role import fit_role_anchors

def seq(*v):return np.eye(64,dtype=np.float32)[list(v)]
def form(prefix):return [seq(*prefix,2,i,3,4) for i in [7,8,9]]

def test_disjunction_of_independently_supported_contexts_and_unseen_fillers():
    forms=[form([10,11]),form([10,12]),form([20,21]),form([20,22])]
    neg=[seq(30,2,i,3,4) for i in [7,8,9]]
    guard=fit_context_cover(forms,neg)
    assert len(guard.terms)==2 and len(guard.covered_forms)==4
    model=fit_role_anchors(forms,3)
    assert covered_crossform(seq(10,11,2,31,3,4),model,guard)[0]==3
    assert covered_crossform(seq(20,21,2,31,3,4),model,guard)[0]==3
    assert covered_crossform(seq(30,2,31,3,4),model,guard)[0] is None

def test_conjunction_required_when_both_markers_occurring_in_distinct_negatives():
    forms=[form([10,11,12]),form([10,11,13])]
    neg=[seq(10,30,2,7,3,4),seq(11,30,2,8,3,4),seq(30,2,9,3,4)]
    guard=fit_context_cover(forms,neg)
    assert len(guard.terms)==1 and len(guard.terms[0])==2
    assert guard.covered_forms==(0,1)

def test_single_unique_form_marker_is_not_a_supported_term():
    forms=[form([10]),form([20])]
    neg=[seq(30,2,i,3,4) for i in [7,8,9]]
    guard=fit_context_cover(forms,neg)
    assert not guard.terms and not guard.covered_forms
