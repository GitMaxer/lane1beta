"""Actual clocked SLL scalar admission before consuming physical credit."""
import pytest
import torch
from test_wave36_prediction_provenance import fixture,sha
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256

def state(m,l):
    return data_sha256({'moe':sha(m),'sll':l.export_state_dict()})

def tensor_ids(l):
    return {k:(id(v),v._version) for k,v in vars(l).items() if isinstance(v,torch.Tensor)}

@pytest.mark.parametrize('bad',[
    {'learning_rate':float('nan')}, {'learning_rate':1e308},
    {'projector_optimizer':'unknown'},
    {'projector_optimizer':'rmsprop','projector_rms_decay':float('nan')},
    {'projector_weight_decay':float('inf')},
    {'projector_weight_decay':1e308,'learning_rate':1.},
    {'projector_optimizer':'rmsprop','projector_rms_decay':1.01},
    {'projector_optimizer':'rmsprop','projector_rms_eps':1e-300},
])
def test_invalid_actual_scalar_before_receipt_consumption_and_exact_retry(bad):
    m,out,l=fixture(compact=True)
    rm,rout,ref=fixture(compact=True)
    prior={k:getattr(l,k) for k in bad}
    for k,v in bad.items():setattr(l,k,v)
    before=state(m,l);ids=tensor_ids(l);receipt=_PREDICTIONS[l];host=torch.get_rng_state().clone()
    with pytest.raises(ValueError):l.learn(out,102,l.token_ids)
    assert state(m,l)==before and tensor_ids(l)==ids
    assert _PREDICTIONS[l] is receipt and not getattr(out,'_credit_used',False)
    assert torch.equal(torch.get_rng_state(),host)
    for k,v in prior.items():setattr(l,k,v)
    assert l.learn(out,102,l.token_ids)==ref.learn(rout,102,ref.token_ids)
    assert state(m,l)==state(rm,ref)
    assert l not in _PREDICTIONS and getattr(out,'_credit_used',False)

@pytest.mark.parametrize('bad',[{'learning_rate':float('nan')},{'projector_optimizer':'bad'},
    {'projector_optimizer':'rmsprop','projector_rms_eps':0.}])
def test_batch_readout_rejects_before_new_vocabulary_or_weights(bad):
    m,_,observed=fixture()
    l=SpikingLanguageLoop(m,seed=20);l.ensure_tokens([101,102])
    for k,v in bad.items():setattr(l,k,v)
    before=state(m,l);ids=tensor_ids(l)
    w=observed.last_features.reshape(1,1,-1).clone()
    with pytest.raises(ValueError):l.learn_batch(w,torch.tensor([[103]]),[101,102,103])
    assert state(m,l)==before and tensor_ids(l)==ids and l.token_ids==[101,102]

def test_physical_step_rejects_before_cortical_step_or_vocabulary_change():
    m,_,_=fixture();l=SpikingLanguageLoop(m,seed=20);l.ensure_tokens([101,102]);l.learning_rate=1e308
    before=state(m,l);called=[]
    def physical(_):called.append(True);raise AssertionError('not authorized')
    with pytest.raises(ValueError):l.step(torch.ones(8),[101,102,103],103,learn=True,cortical_step=physical)
    assert not called and state(m,l)==before

def test_frozen_writers_do_not_consume_irrelevant_invalid_controls():
    m,b,l=fixture(compact=True);rm,rb,ref=fixture(compact=True)
    for q in (l,ref):q.representation_updates_enabled=False;q.projector_updates_enabled=False
    l.learning_rate=float('nan');l.projector_optimizer='bad';l.projector_rms_decay=float('nan')
    a=l.learn(b,102,l.token_ids);r=ref.learn(rb,102,ref.token_ids)
    # Compare actual local response and MoE owner despite unrelated config values.
    assert a==r and sha(m)==sha(rm) and torch.equal(l.w_projector,ref.w_projector)

@pytest.mark.parametrize('optimizer',['sgd','rmsprop'])
def test_existing_finite_native_scalar_configs_still_learn_once(optimizer):
    m,b,l=fixture();l.projector_optimizer=optimizer;l.projector_weight_decay=.01
    result=l.learn(b,102,l.token_ids)
    assert result['updated'] and l not in _PREDICTIONS and torch.isfinite(l.w_projector).all()
