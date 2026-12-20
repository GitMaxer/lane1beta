from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

from tools.probes.p0_two_night_consolidation import answer_probe, awake_interval


class _FakeLife:
    def __init__(self):
        self.cfg = SimpleNamespace(intero_sleep_gain=0.02)
        self.seen_gain = []

    def tick(self, core, _x):
        self.seen_gain.append(self.cfg.intero_sleep_gain)
        core.chemistry.tick += 1


def test_matched_awake_control_suppresses_only_sleep_pressure_source_and_restores_it():
    life = _FakeLife()
    core = SimpleNamespace(
        life=life,
        chemistry=SimpleNamespace(
            tick=10, is_awake=True, phase="awake", s=SimpleNamespace(ado=0.4)),
        moe_cortex=SimpleNamespace(n_in=4),
    )
    assistant = SimpleNamespace(organism=core)

    result = awake_interval(assistant, tick_target=3)

    assert result["ticks_elapsed"] == 3
    assert result["completed_awake"] is True
    assert result["intero_sleep_pressure_suppressed"] is True
    assert result["intero_sleep_gain_restored"] == 0.02
    assert life.seen_gain == [0.0, 0.0, 0.0]


def test_answer_probe_uses_isolated_evaluation_for_each_cohort():
    class _FakeAssistant:
        def __init__(self):
            self.context_entries = 0
            self.calls = []

        @contextmanager
        def evaluation_context(self):
            self.context_entries += 1
            yield self

        def chat(self, prompt, max_tokens):
            self.calls.append((prompt, max_tokens))
            return {
                "pure_weight_generated_response": "answer",
                "generation_route": "beam_decoder",
                "grounded": True,
                "response_passport": {"grounding": {"evidence_kind": "test"}, "sources": [1]},
                "main_beam_entered": True,
                "main_beam_tokens": 1,
            }

    assistant = _FakeAssistant()
    results = answer_probe(assistant)

    assert len(results) == 2
    assert assistant.context_entries == 2
    assert all(max_tokens == 32 for _, max_tokens in assistant.calls)
    assert all(item["query_state_restored"] for item in results)
    assert all(item["grounding_source_count"] == 1 for item in results)
