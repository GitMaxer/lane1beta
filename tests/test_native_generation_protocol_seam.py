"""Diagnostic contracts, NOT a claim of free-generation parity on G3."""
import random

import numpy as np
import torch

from test_v19_spiking_language import tiny_core
from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
from ziwago.organism.trainer_handoff import _runtime_digests


def test_native_teacher_forcing_and_free_onset_have_distinct_policy():
    # Keep this deterministic, isolated fixture. It deliberately raises the
    # fast threshold to reproduce a same-source, same-prompt route mismatch.
    # A true future production-aligned replay mode must receive its own test,
    # not silently redefine this historical TF measurement.
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        seed = 20261206
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        core = tiny_core()
        core._neuromod_reference = core._raw_neuromod_gains()
        core.train_wave_with_neuromodulator_reward([
            TokenizedDialogPair("diagnostic-fixture", [1, 3], [1,2,3,4,5,6,7], 2.5)
        ])
        for c in core.moe_cortex.columns:
            c.pyr.theta.copy_(c.pyr.theta_base + 200)
        anchor = _runtime_digests(core)[0]
        prompt = "What sensory signals?"
        forced = core.teacher_forced_likelihood(prompt, "neurons integrate",
                                                native_trace_diagnostics=True)
        assert forced["scored_token_count"] == 0
        assert _runtime_digests(core)[0] == anchor

        for release in (True, False):
            with core.evaluation_context():
                result = core.pure_neural_generate_response(
                    prompt, max_tokens=1, release_adaptation=release)
                assert result["generation_route"] == "beam_decoder"
                assert result["cortical_fast_adaptation_release"]["applied"] is release
                assert result["token_evidence_trace"][0]["mesh_event_available"] is release
                if release:
                    assert len(result["selected_decoder_decision_token_ids"]) == 1
                else:
                    assert result["generation_finish_reason"] == "no_mesh_event"
                    assert not result["selected_decoder_decision_token_ids"]
            assert _runtime_digests(core)[0] == anchor
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        torch.set_num_threads(threads)
