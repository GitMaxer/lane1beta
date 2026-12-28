"""Pure exact selection controls; actual verifier return capture exercised in V594 probe."""
from dataclasses import replace
import pytest
from tools.probes.deep_research.native_prepared_recall_receipt import make_recall,select_observed_recall

REV="a"*64
CODES=tuple(tuple((i+j)%7 for j in range(8)) for i in range(4))

def capture(t=5,ids=(7,8),scores=(.6,.4),rev=REV):
    return make_recall(t,10,9,rev,CODES,ids,scores)

def select(captures,**kw):
    d=dict(expected_revision=REV,current_tick=6,prior_tuple=(5,[7,8],[.6,.4]),
           recalled_ids=(7,8),recall_scores=(.6,.4),retained_previous_tick=True,
           theta_age=4,prefill_hip_tick=4)
    d.update(kw);return select_observed_recall(captures,**d)

def test_actual_prior_tick_matching_tuple_and_age():
    c=capture()
    assert select((c,))==c
    assert select((c,),retained_previous_tick=False) is None
    d=capture(6)
    assert select((c,d),retained_previous_tick=False)==d
    assert select((c,d))==c

@pytest.mark.parametrize("changes",[
    dict(prior_tuple=None),dict(prior_tuple=(5,[8,7],[.4,.6])),
    dict(prior_tuple=(5,[7,8],[.7,.4])),dict(theta_age=1),
    dict(prefill_hip_tick=5),dict(expected_revision="b"*64),
    dict(current_tick=9),dict(recalled_ids=(7,),recall_scores=(.6,)),
])
def test_unwitnessed_stale_foreign_or_mismatched_refuses(changes):
    assert select((capture(),),**changes) is None

def test_invalid_receipt_or_ambiguous_tick_refused():
    c=capture()
    with pytest.raises(ValueError):replace(c,receipt_sha256="b"*64)
    with pytest.raises(ValueError):select((c,c))
    with pytest.raises(ValueError):select((c,),theta_age=float("nan"))
    with pytest.raises(ValueError):select((c,),current_tick=True)
    with pytest.raises(ValueError):select((c,),recalled_ids=(7,7),recall_scores=(.6,.6))
