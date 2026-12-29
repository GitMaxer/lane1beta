"""Narrow actual SLL raw learning-rate scalar admission, exact current main receiver."""
from decimal import Decimal
import pytest
import torch
from test_wave36_prediction_provenance import fixture, sha
from test_sll_learning_scalar_admission import state, tensor_ids
from ziwago.cortex.spiking_language import SpikingLanguageLoop, _PREDICTIONS

class InvalidFloat(float):
    def __mul__(self, value):
        raise TypeError("raw scalar arithmetic is not supported")

def tracked_state(m,l,canonical):
    # Decimal/subclass cannot enter runtime codec. Inspect all other owner
    # state with only the exact invalid scalar temporarily replaced.
    raw=l.learning_rate
    l.learning_rate=canonical
    try:return state(m,l)
    finally:l.learning_rate=raw

@pytest.mark.parametrize("rate", ["0.1", Decimal("0.1"), InvalidFloat(.1)], ids=["string","decimal","subclass"])
def test_noncanonical_raw_learning_rate_before_credit_and_exact_retry(rate):
    # Actual scored multi-frame native owner; current branch before correction
    # accepts float(rate) but uses rate * mod later. Do not repair fixture state.
    m,out,l=fixture(compact=True)
    rm,rout,ref=fixture(compact=True)
    prior=l.learning_rate
    l.learning_rate=rate
    before=tracked_state(m,l,prior);ids=tensor_ids(l);receipt=_PREDICTIONS[l]
    host=torch.get_rng_state().clone()
    with pytest.raises(ValueError,match="learning_rate"):
        l.learn(out,102,l.token_ids)
    assert l.learning_rate is rate
    assert tracked_state(m,l,prior)==before and tensor_ids(l)==ids
    assert _PREDICTIONS[l] is receipt and not getattr(out,"_credit_used",False)
    assert torch.equal(torch.get_rng_state(),host)
    l.learning_rate=prior
    assert l.learn(out,102,l.token_ids)==ref.learn(rout,102,ref.token_ids)
    assert state(m,l)==state(rm,ref)
    assert l not in _PREDICTIONS and getattr(out,"_credit_used",False)

@pytest.mark.parametrize("rate", ["0.1", Decimal("0.1"), InvalidFloat(.1)], ids=["string","decimal","subclass"])
def test_noncanonical_raw_learning_rate_before_batch_vocab_and_step(rate):
    m,_,observed=fixture()
    l=SpikingLanguageLoop(m,seed=20);l.ensure_tokens([101,102])
    prior=l.learning_rate
    l.learning_rate=rate
    before=tracked_state(m,l,prior);ids=tensor_ids(l);host=torch.get_rng_state().clone()
    w=observed.last_features.reshape(1,1,-1).clone()
    with pytest.raises(ValueError,match="learning_rate"):
        l.learn_batch(w,torch.tensor([[103]]),[101,102,103])
    assert l.learning_rate is rate and tracked_state(m,l,prior)==before and tensor_ids(l)==ids and l.token_ids==[101,102]
    assert torch.equal(torch.get_rng_state(),host)
    called=[]
    def physical(_):called.append(True);raise AssertionError("not authorized")
    with pytest.raises(ValueError,match="learning_rate"):
        l.step(torch.ones(8),[101,102,103],103,learn=True,cortical_step=physical)
    assert not called and tracked_state(m,l,prior)==before and tensor_ids(l)==ids and l.token_ids==[101,102]

@pytest.mark.parametrize("rate", ["0.1", Decimal("0.1"), InvalidFloat(.1)], ids=["string","decimal","subclass"])
def test_noncanonical_raw_learning_rate_inactive_writers_remains_unconsumed(rate):
    m,out,l=fixture(compact=True);rm,rout,ref=fixture(compact=True)
    for x in (l,ref):
        x.representation_updates_enabled=False
        x.projector_updates_enabled=False
    l.learning_rate=rate
    result=l.learn(out,102,l.token_ids)
    expected=ref.learn(rout,102,ref.token_ids)
    assert result==expected and sha(m)==sha(rm)
    assert torch.equal(l.w_projector,ref.w_projector)
    assert l.learning_rate is rate
