from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from tools import mesh_voice


class _TensorStub:
    device = "cpu"

    def to(self, _device):
        return self

    def new_tensor(self, _values):
        return self


class _Loop:
    def __init__(self):
        self.last_spike_nonzero = False
        self.last_mesh_vector_tick_ids = ()
        self.last_zonal_spike_count = 0
        self.last_mesh_winner_count = 0
        self.last_feature_norm = 0.0
        self.last_features = object()


class _Core:
    eos_token_id = 99

    def __init__(self, events):
        self.events = list(events)
        self.log = []
        self.index = 0
        self.last_selected_ca3_pole_indices = []
        self.spiking_language_loop = _Loop()
        self.moe_cortex = SimpleNamespace(
            release_fast_spike_adaptation=lambda: None,
            columns=[],
        )
        self.last_chemistry_actuation = {}
        self.son_column = SimpleNamespace(
            reset_for_new_stimulus=lambda *_args, **_kwargs: None,
            observe_and_reflect_step=lambda **_kwargs: self.log.append(
                ("son", self.index - 1)),
        )
        self.role_filler_binder = SimpleNamespace(extract_slot_bindings=lambda _text: {})

    def evaluation_context(self):
        return nullcontext()

    def encode_text(self, text):
        return [1] if text else []

    def compute_stimulus_vec64(self, _ids):
        return object()

    def _prepare_language_query(self, *_args, **_kwargs):
        return object(), [], None

    def _decoder_query(self, q, _poles):
        return q

    def _language_token_distribution(self, _q, prefix, position, **_kwargs):
        self.index = position + 1
        event = self.events[position]
        self.log.append(("distribution", position, tuple(prefix)))
        loop = self.spiking_language_loop
        loop.last_spike_nonzero = event
        loop.last_mesh_vector_tick_ids = (100 + position, 200 + position)
        loop.last_zonal_spike_count = 3 if event else 0
        loop.last_mesh_winner_count = 2 if event else 0
        loop.last_feature_norm = 1.25 if event else 0.0
        ledger = {
            "mesh_event_available": event,
            "decision_status": "decoder_event_available" if event else "no_mesh_event",
            "channels": {"mesh_decoder": {
                "zonal_spikes": loop.last_zonal_spike_count,
                "mesh_winners": loop.last_mesh_winner_count,
            }},
            "spike_count": float(loop.last_zonal_spike_count),
            "l5_norm": 0.5,
        }
        self.last_chemistry_actuation = {"evidence_ledger": ledger}
        return [1], object(), SimpleNamespace(gating_weights=object()), object()

    def _son_firing_rates_from_output(self, _out):
        return _TensorStub()

    def _son_prediction_errors_from_output(self, _out):
        return _TensorStub()

    def _mark_fo_phrase_boundary(self, token_id):
        self.log.append(("fo", self.index - 1, token_id))
        return token_id == 7

    def get_vec64(self, token_id):
        return token_id


class _Learner:
    def __init__(self, core):
        self.core = core

    def observe(self, _loop, token_id):
        self.core.log.append(("learn", self.core.index - 1, token_id))
        return True


def _run(core, targets):
    records = []
    with patch.object(mesh_voice, "record", side_effect=lambda **row: records.append(row)), \
            patch.object(mesh_voice, "fingerprint", return_value="feature-fp"):
        mesh_voice.collect(core, {"recovery": 0}, [("prompt", "answer")],
                           [targets], _Learner(core), continuous=True)
    return records


def test_teacher_token_observation_occurs_after_distribution_before_next_step():
    core = _Core([True, True])
    _run(core, [7, core.eos_token_id])

    assert core.log == [
        ("distribution", 0, ()),
        ("fo", 0, 7),
        ("son", 0),
        ("learn", 0, 7),
        ("distribution", 1, (7,)),
        ("learn", 1, core.eos_token_id),
    ]


def test_silent_step_skips_observation_and_learning_but_keeps_physical_ticks():
    core = _Core([False, False])
    records = _run(core, [7, core.eos_token_id])

    assert core.log == [
        ("distribution", 0, ()),
        ("distribution", 1, (7,)),
    ]
    trace = records[0]["trace"]
    assert [entry["event_available"] for entry in trace] == [False, False]
    assert [entry["observed"] for entry in trace] == [False, False]
    assert [entry["ticks"] for entry in trace] == [[100, 200], [101, 201]]
    assert [entry["skip_reason"] for entry in trace] == ["no_mesh_event"] * 2
