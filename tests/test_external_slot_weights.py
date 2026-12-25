from types import SimpleNamespace

import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.external_slot_weights import compile_zone_slow_weights, project_slow_weights


def make_zone():
    synapses = {}
    for i, name in enumerate(('w_ff', 'w_fb', 'w_rec')):
        syn = GenesisSynapse(3, 2, USSynapseCfg(sign='inh' if i == 1 else 'exc', density=1.0), seed=i)
        syn.mask[0, 0] = False
        syn.w_slow[0, 0] = 0
        syn.pinned_block_mask = torch.zeros_like(syn.mask)
        syn.pinned_block_mask[0, 1] = True
        synapses[name] = syn
    return SimpleNamespace(**synapses)


def test_differentiable_anatomical_projection_and_no_mutation():
    zone = make_zone()
    syn = zone.w_ff
    before = syn.w_slow.clone()
    proposal = torch.full((2, 3), .1, requires_grad=True)
    candidate = project_slow_weights(syn, proposal)
    candidate.sum().backward()
    assert candidate[0, 0] == 0
    assert candidate[0, 1] == before[0, 1]
    assert proposal.grad[0, 0] == proposal.grad[0, 1] == 0
    assert proposal.grad[1, 0] == 1
    assert torch.equal(syn.w_slow, before)


def test_foreign_rule_requires_chemistry_only_and_explicit_projection():
    zone = make_zone()
    original = zone.w_fb.w_slow.clone()
    proposed = torch.full_like(original, 100.)  # invalid positive inhibitory weights
    with pytest.raises(ValueError, match='chemistry_gain_only'):
        compile_zone_slow_weights(zone, {'w_fb': proposed}, learning_rule_id='bptt_v1', live_refinement_mode='same_rule_local')
    with pytest.raises(ValueError, match='violates'):
        compile_zone_slow_weights(zone, {'w_fb': proposed}, learning_rule_id='bptt_v1', live_refinement_mode='chemistry_gain_only')
    candidate = compile_zone_slow_weights(zone, {'w_fb': proposed}, learning_rule_id='bptt_v1',
                                           live_refinement_mode='chemistry_gain_only', allow_projection=True)
    assert candidate.report['synapses']['w_fb']['off_mask_values_removed'] == 1
    assert candidate.report['synapses']['w_fb']['protected_changes_rejected'] == 1
    assert candidate.report['synapses']['w_fb']['out_of_bounds_values_clipped'] == 4
    assert torch.equal(zone.w_fb.w_slow, original)
    assert candidate.weights['w_fb'][0, 1] == original[0, 1]
    assert (candidate.weights['w_fb'] <= 0).all()
    assert torch.equal(candidate.weights['w_ff'], zone.w_ff.w_slow)
    assert candidate.weights['w_ff'].data_ptr() != zone.w_ff.w_slow.data_ptr()
    assert not candidate.report['assimilation_claimed']
