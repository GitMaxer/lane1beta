from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from tools import mesh_voice


class _Loop:
    last_spike_nonzero = False
    last_mesh_vector_tick_ids = ()
    last_feature_norm = 0.0
    last_features = object()


class _Core:
    eos_token_id = 99

    def __init__(self):
        self.query_calls = []
        self.generation_calls = []
        self.spiking_language_loop = _Loop()
        self.moe_cortex = SimpleNamespace(
            release_fast_spike_adaptation=lambda: None, columns=[])
        self.role_filler_binder = SimpleNamespace(
            extract_slot_bindings=lambda _prompt: {})
        self.son_column = SimpleNamespace(reset_for_new_stimulus=lambda *_a, **_k: None)
        self.last_chemistry_actuation = {}
        self.last_selected_ca3_pole_indices = []
        self.last_selected_ca3_pole_resonances = []

    def evaluation_context(self):
        return nullcontext()

    def encode_text(self, text):
        return [1] if text else []

    def compute_stimulus_vec64(self, _ids):
        return object()

    def _prepare_language_query(self, prompt, raw, **kwargs):
        self.query_calls.append((prompt, kwargs))
        return object(), [], None

    def _decoder_query(self, query, _poles):
        return query

    def _language_token_distribution(self, *_args, **_kwargs):
        return [], object(), object(), object()

    def pure_neural_generate_response(self, prompt, **kwargs):
        self.generation_calls.append((prompt, kwargs))
        return {
            "generation_finish_reason": "max_tokens",
            "pure_weight_generated_response": "ok",
            "selected_decoder_decision_token_ids": [],
            "token_evidence_trace": [],
        }


class _Learner:
    def observe(self, *_args):
        return False


def test_collect_forwards_configured_query_mode_using_prompt_only():
    core = _Core()
    with patch.object(mesh_voice, "record"), patch.object(
            mesh_voice, "fingerprint", return_value="fp"):
        mesh_voice.collect(
            core, {"recovery": 0, "query_preparation_mode": "consistent"},
            [("subject eats object", "target-only")], [[99]], _Learner(), True)

    prompt, options = core.query_calls[0]
    assert prompt == "subject eats object"
    assert options["query_preparation_mode"] == "consistent"
    assert "target-only" not in prompt


def test_generate_forwards_configured_query_mode():
    core = _Core()
    mesh_voice.generate(
        core, "subject eats object",
        {"recovery": 0, "query_preparation_mode": "consistent"}, 1)

    prompt, options = core.generation_calls[0]
    assert prompt == "subject eats object"
    assert options["query_preparation_mode"] == "consistent"
