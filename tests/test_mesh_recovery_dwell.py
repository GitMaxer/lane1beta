"""Bounded, opt-in recovery dwell for an otherwise silent spiking mesh."""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from test_v19_spiking_language import tiny_core
from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
from ziwago.organism_core import ZiwagoOrganism


def _trained_tiny_core():
    seed = 20261206
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    core = tiny_core()
    # Synthetic freshly constructed owner: establish the same explicit baseline
    # used by current native fixtures, rather than bypassing runtime admission.
    core._neuromod_reference = core._raw_neuromod_gains()
    core.train_wave_with_neuromodulator_reward([
        TokenizedDialogPair(
            "diagnostic-fixture", [1, 3], [1, 2, 3, 4, 5, 6, 7], 2.5)
    ])
    return core


def _assert_runtime_tree_equal(test_case, left, right):
    if isinstance(left, torch.Tensor):
        test_case.assertIsInstance(right, torch.Tensor)
        test_case.assertEqual(left.dtype, right.dtype)
        test_case.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test_case.assertIsInstance(right, dict)
        test_case.assertEqual(set(left), set(right))
        for key in left:
            _assert_runtime_tree_equal(test_case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test_case.assertIsInstance(right, type(left))
        test_case.assertEqual(len(left), len(right))
        for lhs, rhs in zip(left, right):
            _assert_runtime_tree_equal(test_case, lhs, rhs)
    else:
        test_case.assertEqual(left, right)


class TestMeshRecoveryDwell(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_release_and_branch_restore_remain_rollback_safe(self):
        core = _trained_tiny_core()
        before = core.export_runtime_state()
        branch = core.export_language_dynamic_state()
        with core.evaluation_context():
            report = core.moe_cortex.release_fast_spike_adaptation()
            self.assertTrue(report["applied"])
            for column in core.moe_cortex.columns:
                self.assertTrue(torch.equal(column.pyr.theta, column.pyr.theta_base))
        _assert_runtime_tree_equal(self, before, core.export_runtime_state())

        core.moe_cortex.release_fast_spike_adaptation()
        core.load_language_dynamic_state(branch)
        _assert_runtime_tree_equal(self, branch, core.export_language_dynamic_state())

    def test_default_budget_keeps_recovery_off(self):
        core = _trained_tiny_core()
        result = core.pure_neural_generate_response(
            "What sensory signals?", max_tokens=8, enable_active_inference=False)
        self.assertEqual(result["mesh_recovery"], {
            "enabled": False,
            "executed": False,
            "extra_windows_per_silent_token_cap": 0,
            "extra_windows_used": 0,
            "extra_ticks_used": 0,
        })
        for ledger in result["token_evidence_trace"]:
            dwell = ledger.get("adaptive_dwell", {})
            self.assertNotIn("recovery_windows", dwell)

    def test_organism_wrapper_forwards_recovery_option(self):
        organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
        organism.emergent_ontology = SimpleNamespace(
            discover_emergent_role_bindings=lambda _prompt: {})
        organism.core_organism = Mock()
        organism.core_organism.pure_neural_generate_response.return_value = {}
        organism.generate_response("test prompt", mesh_recovery_extra_windows=5)
        call = organism.core_organism.pure_neural_generate_response.call_args
        self.assertEqual(call.kwargs["mesh_recovery_extra_windows"], 5)

    def test_recovery_is_bounded_reuses_input_and_does_not_repeat_token_onset(self):
        core = _trained_tiny_core()
        life_type = type(core.life)
        original_present = life_type.present
        calls = []

        def watch_present(life, owner, x, *args, **kwargs):
            result = original_present(life, owner, x, *args, **kwargs)
            if "token_event_at_start" in kwargs:
                calls.append((x.detach().clone(), kwargs["token_event_at_start"],
                              tuple(result.zone_event_frames)))
            return result

        weights = core.spiking_language_loop.w_projector.clone()
        updates = core.spiking_language_loop.total_updates
        with patch.object(life_type, "present", watch_present):
            result = core.pure_neural_generate_response(
                "What sensory signals?", max_tokens=8,
                enable_active_inference=False, mesh_recovery_extra_windows=16)

        self.assertTrue(torch.equal(weights, core.spiking_language_loop.w_projector))
        self.assertEqual(updates, core.spiking_language_loop.total_updates)
        groups = []
        for x, token_onset, frames in calls:
            if token_onset:
                groups.append([])
            else:
                self.assertTrue(groups)
                self.assertTrue(torch.equal(x, groups[-1][0][0]))
            groups[-1].append((x, token_onset, frames))
        self.assertTrue(any(len(group) > 1 for group in groups),
                        "fixture did not exercise a recovery window")
        for group in groups:
            self.assertLessEqual(len(group), 17)
            self.assertTrue(group[0][1])
            self.assertFalse(any(row[1] for row in group[1:]))
            for _, _, frames in group[:-1]:
                self.assertFalse(any(
                    bool((frame.mesh_final_source >= 0).any()) for frame in frames))

        telemetry = result["mesh_recovery"]
        self.assertTrue(telemetry["enabled"])
        self.assertLessEqual(telemetry["extra_windows_used"], 16 * max(1, result["main_beam_tokens"]))
        self.assertGreater(telemetry["extra_ticks_used"], 0)
        self.assertGreater(result["main_beam_tokens"], 0)

    def test_exhausted_budget_keeps_no_mesh_event_as_no_decision(self):
        core = _trained_tiny_core()
        result = core.pure_neural_generate_response(
            "What sensory signals?", max_tokens=8,
            enable_active_inference=False, mesh_recovery_extra_windows=1)
        self.assertEqual(result["generation_finish_reason"], "no_mesh_event")
        self.assertFalse(core.spiking_language_loop.last_spike_nonzero)
        self.assertEqual(float(core.spiking_language_loop.last_features.norm()), 0.0)
        self.assertTrue(result["mesh_recovery"]["enabled"])

    def test_recovery_rolls_back_inside_evaluation(self):
        core = _trained_tiny_core()
        before = core.export_runtime_state()
        with core.evaluation_context():
            core.pure_neural_generate_response(
                "What sensory signals?", max_tokens=8,
                enable_active_inference=False, mesh_recovery_extra_windows=16)
        _assert_runtime_tree_equal(self, before, core.export_runtime_state())

    def test_budget_validation_happens_before_generation_mutates_state(self):
        core = _trained_tiny_core()
        before = core.export_runtime_state()
        for invalid in (True, -1, 17, 1.5):
            with self.subTest(value=invalid):
                with self.assertRaises(ValueError):
                    core.pure_neural_generate_response(
                        "What sensory signals?", mesh_recovery_extra_windows=invalid)
                _assert_runtime_tree_equal(self, before, core.export_runtime_state())


if __name__ == "__main__":
    unittest.main()
