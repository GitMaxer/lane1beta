import numpy as np
import pytest
from tools.probes.deep_research.native_contextual_role import fit_role_anchors,locate_role

def seq(ids):return np.eye(64,dtype=np.float32)[list(ids)]

def test_open_filler_without_identity_lookup_and_insertions():
    m=fit_role_anchors([[seq([1,2,k,3,4]) for k in (10,11,12)],
                        [seq([5,2,k,3,6]) for k in (10,11,12)]],2)
    assert locate_role(seq([7,1,2,20,3,4]),m)[0]==3
    assert locate_role(seq([5,2,21,3,6]),m)[0]==2
    assert locate_role(seq([1,7,2,22,3,4]),m)[0]==3

def test_missing_and_two_bracketed_roles_decline():
    m=fit_role_anchors([[seq([1,2,k,3,4]) for k in (10,11,12)]],2)
    assert locate_role(seq([5,20,6]),m)[0] is None
    assert locate_role(seq([1,2,20,3,4,1,2,21,3,4]),m)[0] is None

def test_conflicting_input_views_refuse():
    with pytest.raises(ValueError,match="paired role"):
        fit_role_anchors([[seq([1,k,2]) for k in (10,11,12)],
                          [seq([3,k,4]) for k in (10,12,11)]],1)

def test_crossform_composition_requires_two_direct_anchors_and_refuses_two_roles():
    from tools.probes.deep_research.native_contextual_role import locate_role_crossform
    m=fit_role_anchors([[seq([1,2,k,3,4]) for k in (10,11,12)],
                        [seq([5,6,k,7,8]) for k in (10,11,12)]],2)
    assert locate_role_crossform(seq([1,2,20,7,8]),m)[0]==2
    assert locate_role_crossform(seq([1,2,20,9,8]),m)[0] is None
    assert locate_role_crossform(seq([1,2,20,7,8,5,6,21,3,4]),m)[0] is None

def test_open_multitoken_span_exact_bracket_and_ambiguity():
    from tools.probes.deep_research.native_contextual_role import locate_role_span_crossform
    m=fit_role_anchors([[seq([1,2,k,3,4]) for k in (10,11,12)],
                        [seq([5,6,k,7,8]) for k in (10,11,12)]],2)
    assert locate_role_span_crossform(seq([1,2,20,21,22,7,8]),m)[0]==(2,5)
    assert locate_role_span_crossform(seq([1,2,20,21,22,23,24,7,8]),m)[0] is None
    assert locate_role_span_crossform(seq([1,2,20,7,8,5,6,21,3,4]),m)[0] is None
