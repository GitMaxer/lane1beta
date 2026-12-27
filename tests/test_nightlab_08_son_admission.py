"""SON admission on actual integrated six-zone synthetic CPU owner."""
import random
import numpy as np
import pytest
import torch
from tools.probes.nightlab_round08_son_receipts import fixture
from ziwago.organism.trainer_handoff import data_sha256


@pytest.fixture(autouse=True)
def isolated_rng():
    states=(random.getstate(),np.random.get_state(),torch.random.get_rng_state(),torch.get_num_threads())
    torch.set_num_threads(1)
    try:yield
    finally:
        random.setstate(states[0]);np.random.set_state(states[1]);torch.random.set_rng_state(states[2]);torch.set_num_threads(states[3])


def initialized():
    core=fixture(); son=core.son_column
    son.reset_for_new_stimulus(torch.eye(64)[0])
    output=core.life.present(core,torch.ones(64)*.1,plastic_override=False,
                             hippocampal_learning_override=False,route_lock_ids=[0,2])
    args=dict(col_firing_rates=core._son_firing_rates_from_output(output),
              col_somatic_errors=core._son_prediction_errors_from_output(output),
              col_apical_errors=torch.zeros(6),col_gating_weights=output.gating_weights,
              candidate_token_vec64=torch.eye(64)[1], is_sentence_boundary_punct=False,
              tokens_generated_so_far=1,learn=False)
    assert output.zone_event_frames and core.chemistry.tick>0
    return core,son,args


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),True,-1.])
def test_reset_rejects_bad_epistemic_input_before_overwriting_owner(bad):
    core,son,_=initialized(); before=data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError,match='initial_epistemic_drive'):
        son.reset_for_new_stimulus(torch.eye(64)[2],initial_epistemic_drive=bad)
    assert data_sha256(core.export_runtime_state())==before


@pytest.mark.parametrize('field,bad,match',[
    ('tokens_generated_so_far','one','tokens_generated_so_far'),
    ('tokens_generated_so_far',-1,'tokens_generated_so_far'),
    ('tokens_generated_so_far',True,'tokens_generated_so_far'),
    ('tokens_generated_so_far',1.25,'tokens_generated_so_far'),
    ('learn','false','learn'),
    ('is_sentence_boundary_punct','false','is_sentence_boundary_punct'),
    ('syntax_transition_support',-1.,'syntax_transition_support'),
    ('domain_conflict_energy',-1.,'domain_conflict_energy'),
    ('col_firing_rates',torch.full((6,),-1.),'col_firing_rates'),
    ('col_somatic_errors',torch.full((6,),-1.),'col_somatic_errors'),
    ('col_apical_errors',torch.full((6,),-1.),'col_apical_errors'),
    ('col_gating_weights',torch.full((6,),-1.),'col_gating_weights'),
    ('candidate_token_vec64',torch.ones(64,dtype=torch.complex64)*(1+1j),'candidate_token_vec64'),
    ('col_apical_errors',torch.ones(6,dtype=torch.complex64)*(1+1j),'col_apical_errors'),
])
def test_bad_native_son_observation_cannot_change_exact_owner(field,bad,match):
    core,son,args=initialized();before=data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError,match=match):son.observe_and_reflect_step(**{**args,field:bad,'learn':bad if field=='learn' else True})
    assert data_sha256(core.export_runtime_state())==before
    # A rejected receipt must not break the next valid observation.
    result=son.observe_and_reflect_step(**args)
    assert torch.isfinite(result.trn_column_gain_modulation).all()
    assert son.total_son_steps==1


def test_finite_overflow_observation_rejects_before_reservoir_or_credit_commit():
    core,son,args=initialized();before=data_sha256(core.export_runtime_state())
    maximum=torch.full((6,),torch.finfo(torch.float32).max)
    with pytest.raises(ValueError,match='Nonfinite SON observation candidate'):
        son.observe_and_reflect_step(**{**args,'col_somatic_errors':maximum,'col_apical_errors':maximum,'learn':True})
    assert data_sha256(core.export_runtime_state())==before


def test_large_finite_stimulus_preserves_direction_and_candidate_observation():
    core,son,args=initialized()
    # Unit vector with representable FP32 components but overflowing FP32 norm.
    large=torch.full((64,),1e30);direction=torch.full((64,),.125)
    son.reset_for_new_stimulus(large)
    assert torch.equal(son.current_stimulus_vec,direction)
    assert torch.equal(son.running_thought_vec,direction)
    anchor=core.export_runtime_state();before=data_sha256(anchor)
    a=son.observe_and_reflect_step(**{**args,'candidate_token_vec64':large})
    after=data_sha256(core.export_runtime_state())
    core.load_runtime_state(anchor,remove_missing_attributes=True)
    assert data_sha256(core.export_runtime_state())==before
    b=son.observe_and_reflect_step(**{**args,'candidate_token_vec64':direction})
    assert data_sha256(core.export_runtime_state())==after
    assert a.son_semantic_alignment_cos==b.son_semantic_alignment_cos==1.
