"""Native public generation admission; CPU synthetic vocabulary only."""
import random
import numpy as np
import pytest
import torch
from unittest.mock import patch
from functools import wraps
from test_v19_spiking_language import tiny_core
from tools.probes.nightlab_round05_native_response import fixture
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.trace_capture import capture_native_observations


@pytest.fixture(autouse=True)
def isolated_rng():
    states=(random.getstate(),np.random.get_state(),torch.random.get_rng_state(),torch.get_num_threads())
    try:
        yield
    finally:
        random.setstate(states[0]); np.random.set_state(states[1]); torch.random.set_rng_state(states[2]); torch.set_num_threads(states[3])


def seeded_core():
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    c=tiny_core(); c._neuromod_reference=c._raw_neuromod_gains()
    c.external_online_learning_allowed=True; c.external_online_learning_passes=1
    return c


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),True,1.9,-1,'2',None])
def test_invalid_generation_budget_precedes_explicit_native_teaching(bad):
    torch.set_num_threads(1)
    c=seeded_core(); before=data_sha256(c.export_runtime_state()); tick=int(c.chemistry.tick)
    with pytest.raises(ValueError,match='max_tokens must be a nonnegative integer'):
        c.pure_neural_generate_response('Remember that neurons integrate sensory signals basal dendrites',max_tokens=bad)
    assert c.total_pairs_trained==0 and c.total_tokens_trained==0
    assert int(c.chemistry.tick)==tick
    assert data_sha256(c.export_runtime_state())==before


def test_native_teacher_forcing_rejects_embedded_or_terminal_eos_before_prefill():
    torch.set_num_threads(1)
    c=fixture(19,capacitance=.1,ff_strength=2.,dwell=3)
    for i in range(32): c.dendritic_plateau_readout._ensure_token_col(i)
    original=c.encode_text
    # Synthetic test codec explicitly supports special terminal ID; no claim
    # about literal special-token strings with production GPT2 assets.
    c.encode_text=lambda text: [c.eos_token_id,3] if text=='bad eos' else [3,c.eos_token_id] if text=='end eos' else original(text)
    before=data_sha256(c.export_runtime_state()); tick=int(c.chemistry.tick)
    physical_ticks=[]
    native_tick=type(c.life).tick
    @wraps(native_tick)
    def observed_tick(life, owner, *args, **kwargs):
        physical_ticks.append(int(owner.chemistry.tick))
        return native_tick(life,owner,*args,**kwargs)
    with patch.object(type(c.life),'tick',observed_tick):
        for reference in ('bad eos','end eos'):
            result=c.teacher_forced_likelihood('Which neurons',reference,native_trace_diagnostics=True)
            assert result=={'available':False,'reason':'Reference must contain content only, without EOS.'}
            assert not physical_ticks and int(c.chemistry.tick)==tick
            assert data_sha256(c.export_runtime_state())==before
    # Positive control: normal text still executes all content and the single
    # termination observation, and evaluation rolls back its actual ticks.
    with capture_native_observations(c.spiking_language_loop) as cap:
        result=c.teacher_forced_likelihood('Which neurons','neurons',native_trace_diagnostics=True)
    assert result['available'] and result['termination']['available']
    assert len(cap.observations)==2 and result['measured_physical_ticks']>0
    assert data_sha256(c.export_runtime_state())==before
