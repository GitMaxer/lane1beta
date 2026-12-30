"""Detached receipt contracts and actual tiny native CPU TDR comparisons."""
import unittest

from tools.probes.frontier_tdr_ablation import _bind_calls, compare_first_decision


class ObservationContracts(unittest.TestCase):
    def fixtures(self):
        call = {"tick_before": 4, "proposal_present": False, "selected_tokens": [],
                "context_score_count": 0}
        obs = {"registered_vocabulary": 10, "tdr_norm": 0.0, "tdr_context_candidates": 0,
               "readout_context_candidates": 8, "read_sha256": "a" * 64, "score_sha256": "b" * 64}
        receipt = {"tick_before": 4, "vocabulary": 10, "eventful": True}
        return call, obs, receipt

    def test_actual_off_receipt_checks(self):
        call, obs, receipt = self.fixtures()
        self.assertEqual(_bind_calls(False, [call], [obs], [receipt]),
                         {"proposal_calls": 0, "nonzero_cue_calls": 0, "eventful_calls": 1})

    def test_sham_or_unbound_receipts_refused(self):
        for field, value in (("tdr_norm", 1.0), ("registered_vocabulary", 11),
                             ("tdr_context_candidates", 1)):
            call, obs, receipt = self.fixtures()
            obs[field] = value
            with self.assertRaises(ValueError):
                _bind_calls(False, [call], [obs], [receipt])
        call, obs, receipt = self.fixtures()
        call["proposal_present"] = True
        with self.assertRaises(ValueError):
            _bind_calls(False, [call], [obs], [receipt])
        with self.assertRaises(ValueError):
            _bind_calls(False, [], [obs], [receipt])

    def test_comparison_does_not_confuse_silence_with_wrong_score(self):
        on = {"tdr_calls": [{"eventful": True, "tdr_norm": 1.0,
                             "read_sha256": "a", "score_sha256": "b"}],
              "raw_decisions": [{"argmax": 7}], "completed_correct": True}
        off = {"tdr_calls": [{"eventful": False, "tdr_norm": 0.0,
                              "read_sha256": "c", "score_sha256": "d"}],
               "raw_decisions": [{"argmax": None}], "completed_correct": False}
        result = compare_first_decision(on, off)
        assert result["on_cue_observed"] and not result["off_eventful"]
        assert result["read_changed"] is result["scores_changed"] is result["argmax_changed"] is None
        off["tdr_calls"][0]["eventful"] = True
        off["raw_decisions"][0]["argmax"] = 8
        result = compare_first_decision(on, off)
        assert result["read_changed"] and result["scores_changed"] and result["argmax_changed"]


# Keep the contract unit tests importable without torch. The native tests
# below are selected by GitHub CPU CI with its existing tiny native fixture.
try:
    import pytest
    import torch
except ImportError:
    pytest = None

if pytest is not None:
    from test_trace_first_trainer import tiny
    from test_nightlab_07_generation_receipts import configure, sha, CASE
    from tools.probes.frontier_tdr_ablation import run_paired_tdr_ablation
    from ziwago.organism.trainer_handoff import runtime_source_sha256

    def test_native_paired_tdr_intervention_and_exact_rollback(tiny):
        core = configure(tiny, True)
        for token_id in range(1, 8):
            core.dendritic_plateau_readout._ensure_token_col(token_id)
        before = sha(core)
        report = run_paired_tdr_ablation(
            core, [CASE], expected_runtime_sha256=runtime_source_sha256(), max_tokens=2)
        pair = report["pairs"][0]
        assert report["rollback_verified"] and not report["release_permitted"]
        assert report["registered_vocabulary"] == 32
        assert report["pair_count"] == 1
        assert pair["on"]["proposal_calls"] > 0
        assert pair["off"]["proposal_calls"] == pair["off"]["nonzero_cue_calls"] == 0
        assert all(call["registered_vocabulary"] == 32 for arm in ("on", "off")
                   for call in pair[arm]["tdr_calls"])
        assert sha(core) == before
        assert "_language_token_distribution" not in vars(core)
        assert "_language_tdr_context_scores" not in vars(core)

    def test_native_wrong_pin_rejected_before_rollout(tiny):
        core = configure(tiny, True)
        before = sha(core)
        with pytest.raises(ValueError, match="source SHA"):
            run_paired_tdr_ablation(core, [CASE], expected_runtime_sha256="0" * 64)
        assert sha(core) == before
