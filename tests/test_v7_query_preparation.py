import ast
import importlib.util
from pathlib import Path
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from ziwago.cognition.language.query_preparation import (
    build_ordered_residual,
    finish_ordered_residual,
    prepare_one_pole,
    prepare_ordered_residual_input,
    select_prep_pole,
)
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Organism

_V7_RUNNER = Path(__file__).resolve().parents[1] / "reports/speech/ZIWAGO-V7_lab/run_v7_paired_generation.py"
_RUNNER = None
if _V7_RUNNER.is_file():
    _SPEC = importlib.util.spec_from_file_location("ziwago_v7_runner_under_test", _V7_RUNNER)
    _RUNNER = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(_RUNNER)


class QueryPreparationV7Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3117)
        self.native = torch.randn(64)
        self.native = torch.nn.functional.normalize(self.native, dim=0)
        tangent = torch.randn(64)
        tangent -= torch.dot(tangent, self.native) * self.native
        self.chosen = torch.nn.functional.normalize(
            0.6 * self.native + 0.8 * torch.nn.functional.normalize(tangent, dim=0), dim=0)

    def test_selectors_preserve_expected_prep_poles_and_return_chosen(self):
        for arm, expected in (("legacy", self.native), ("consistent", self.chosen)):
            calls = []
            result = prepare_one_pole(
                self.native, self.chosen, arm,
                lambda vector, offset: torch.roll(vector, offset, dims=0),
                lambda pole, poles, **options: calls.append((pole, poles, options)),
                fast=True,
            )
            self.assertIs(result, self.chosen)
            self.assertEqual(len(calls), 1)
            self.assertIs(calls[0][0], expected)
            self.assertIs(calls[0][1][0], expected)
            self.assertEqual(calls[0][2], {"fast": True})

    def test_angle_control_matches_native_angle_and_chosen_norm(self):
        control = select_prep_pole(
            self.native, self.chosen, "angle_control",
            lambda vector, offset: torch.roll(vector, offset, dims=0),
        )
        native_cos = torch.dot(self.native, self.chosen) / (
            self.native.norm() * self.chosen.norm())
        control_cos = torch.dot(self.native, control) / (
            self.native.norm() * control.norm())
        self.assertAlmostEqual(float(control.norm()), float(self.chosen.norm()), places=6)
        self.assertAlmostEqual(float(control_cos), float(native_cos), places=6)

    def test_degenerate_angle_control_returns_chosen_and_invalid_width_fails(self):
        collinear = torch.nn.functional.normalize(self.native, dim=0)
        result = select_prep_pole(self.native, collinear, "angle_control",
                                  lambda vector, offset: torch.roll(vector, offset, dims=0))
        self.assertIs(result, collinear)
        with self.assertRaises(ValueError):
            select_prep_pole(self.native[:32], self.chosen[:32], "legacy", torch.roll)

    def test_ordered_query_builder_is_prompt_only_and_transmits_once(self):
        ids = [3, 5, 8]
        vectors = {token_id: torch.randn(64) for token_id in ids}
        calls = []

        class FakeCore:
            def encode_text(self, prompt):
                raise AssertionError("caller should reuse the already encoded BPE input")

            def get_vec64(self, token_id):
                return vectors[token_id]

            def _transmit_temporal_vector(self, value):
                calls.append(value.detach().clone())
                return torch.nn.functional.normalize(value, dim=0)

        rng_before = torch.get_rng_state().clone()
        np_before = np.random.get_state()
        chosen, report = build_ordered_residual(FakeCore(), "prompt only", self.native,
                                                token_ids=ids)
        self.assertEqual(len(calls), 1)
        self.assertEqual(report["prompt_ids"], ids)
        self.assertEqual(len(report["chosen_pole"]), 64)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
        np_after = np.random.get_state()
        self.assertEqual(np_before[0], np_after[0])
        self.assertTrue(np.array_equal(np_before[1], np_after[1]))
        self.assertEqual(np_before[2:], np_after[2:])
        self.assertTrue(torch.isfinite(chosen).all())
        self.assertAlmostEqual(float(chosen.norm()), 1.0, places=6)
        expected_ordered = torch.as_tensor(
            __import__("ziwago.cognition.language.query_preparation", fromlist=["_ordered_bind"])
            ._ordered_bind(torch.stack([vectors[i] for i in ids]).numpy()),
            dtype=self.native.dtype,
        )
        self.assertTrue(torch.equal(calls[0], expected_ordered))

    def test_legacy_transmits_after_native_prep_and_consistent_before(self):
        ids = [3, 5, 8]
        vectors = {token_id: torch.randn(64) for token_id in ids}
        prep_inputs = []
        events = []
        output = SimpleNamespace(active_expert_names=["zone-a"])

        def make_core():
            def transmit(value):
                events.append("transmit")
                return torch.nn.functional.normalize(value, dim=0)
            core = SimpleNamespace(
                QUERY_PREPARATION_MODES=Organism.QUERY_PREPARATION_MODES,
                encode_text=lambda text: list(ids),
                get_vec64=lambda token_id: vectors[int(token_id)],
                _language_concept_labels=lambda token_ids: ["prompt-concept"],
                compute_clause_attractor_poles=Mock(return_value=[self.native]),
                _transmit_temporal_vector=transmit,
                _require_life=lambda: SimpleNamespace(hippo=None),
                _single_tick_cortical_step=lambda value, **options: (
                    events.append("prep"), prep_inputs.append(value.detach().clone()), output)[2],
                last_cortical_trajectory_trace=[],
            )
            core._prepare_language_sequence = lambda q_vec, clause_poles=None, **options: (
                Organism._prepare_language_sequence(core, q_vec, clause_poles, **options))
            return core

        legacy = make_core()
        q_legacy, _, _ = Organism._prepare_language_query(
            legacy, "a prompt", self.native, fast=True, query_preparation_mode="legacy")
        self.assertEqual(events, ["prep", "prep", "transmit"])
        legacy_prep = [x.clone() for x in prep_inputs]

        events.clear(); prep_inputs.clear()
        consistent = make_core()
        q_consistent, _, _ = Organism._prepare_language_query(
            consistent, "a prompt", self.native, fast=True,
            query_preparation_mode="consistent")
        self.assertEqual(events, ["transmit", "prep", "prep"])
        self.assertTrue(torch.equal(q_legacy, q_consistent))
        self.assertTrue(torch.equal(legacy_prep[0], self.native))
        self.assertTrue(torch.equal(legacy_prep[1], torch.nn.functional.normalize(
            torch.roll(self.native, shifts=1, dims=-1), p=2, dim=-1)))
        self.assertTrue(torch.equal(prep_inputs[0], q_consistent))
        self.assertTrue(torch.equal(prep_inputs[1], torch.nn.functional.normalize(
            torch.roll(q_consistent, shifts=1, dims=-1), p=2, dim=-1)))

    def test_consistent_builder_leaves_global_rng_untouched(self):
        ids = [3, 5, 8]
        vectors = {token_id: torch.randn(64) for token_id in ids}
        core = SimpleNamespace(
            encode_text=lambda text: list(ids),
            get_vec64=lambda token_id: vectors[int(token_id)],
            _transmit_temporal_vector=lambda value: torch.nn.functional.normalize(value, dim=0),
        )
        torch_state = torch.get_rng_state().clone()
        np_state = np.random.get_state()
        raw, report = prepare_ordered_residual_input(core, "prompt", self.native)
        chosen, report = finish_ordered_residual(core, self.native, raw, report)
        self.assertEqual(report["prompt_ids"], ids)
        self.assertEqual(report["ordered_input"].shape, (64,))
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        after = np.random.get_state()
        self.assertEqual(np_state[0], after[0])
        self.assertTrue(np.array_equal(np_state[1], after[1]))
        self.assertEqual(np_state[2:], after[2:])
        self.assertAlmostEqual(float(chosen.norm()), 1.0, places=6)

    def test_multi_pole_requests_keep_the_native_route(self):
        alternate = torch.nn.functional.normalize(torch.randn(64), dim=0)
        output = SimpleNamespace(active_expert_names=["native-route"])
        sequence = Mock(return_value=output)
        core = SimpleNamespace(
            QUERY_PREPARATION_MODES=Organism.QUERY_PREPARATION_MODES,
            encode_text=lambda text: [3, 5],
            _language_concept_labels=lambda token_ids: ["native-concept"],
            compute_clause_attractor_poles=Mock(return_value=[self.native, alternate]),
            _prepare_language_sequence=sequence,
            _transmit_temporal_vector=Mock(side_effect=AssertionError("multi-pole route must not transmit")),
        )
        query, poles, first = Organism._prepare_language_query(
            core, "a prompt", self.native, query_preparation_mode="consistent")
        self.assertIs(query, self.native)
        self.assertEqual(len(poles), 2)
        self.assertIs(poles[0], self.native)
        self.assertIs(poles[1], alternate)
        self.assertIs(first, output)
        sequence.assert_called_once()
        self.assertIs(sequence.call_args.args[0], self.native)
        self.assertIs(sequence.call_args.args[1], poles)
        core._transmit_temporal_vector.assert_not_called()

    def test_public_generation_entrypoints_forward_the_opt_in(self):
        root = Path(__file__).resolve().parents[1]
        core_tree = ast.parse((root / "ziwago/organism_core.py").read_text(encoding="utf-8-sig"))
        assistant_tree = ast.parse((root / "ziwago_assistant.py").read_text(encoding="utf-8-sig"))
        core_method = next(node for node in ast.walk(core_tree)
                           if isinstance(node, ast.FunctionDef) and node.name == "generate_response")
        assistant_method = next(node for node in ast.walk(assistant_tree)
                                if isinstance(node, ast.FunctionDef) and node.name == "chat")
        core_args = core_method.args.posonlyargs + core_method.args.args + core_method.args.kwonlyargs
        assistant_args = (assistant_method.args.posonlyargs + assistant_method.args.args
                          + assistant_method.args.kwonlyargs)
        self.assertIn("query_preparation_mode", {arg.arg for arg in core_args})
        self.assertIn("query_preparation_mode", {arg.arg for arg in assistant_args})
        self.assertIn("query_preparation_mode", ast.unparse(core_method))
        self.assertIn("query_preparation_mode", ast.unparse(assistant_method))

    def test_flat_query_consistent_path_reuses_one_pole_for_two_existing_prep_ticks(self):
        ids = [3, 5, 8]
        vectors = {token_id: torch.randn(64) for token_id in ids}
        prep_inputs = []
        transmit_calls = []
        output = SimpleNamespace(active_expert_names=["zone-a"])

        core = SimpleNamespace(
            QUERY_PREPARATION_MODES=Organism.QUERY_PREPARATION_MODES,
            encode_text=lambda text: list(ids),
            get_vec64=lambda token_id: vectors[int(token_id)],
            _language_concept_labels=lambda token_ids: ["prompt-concept"],
            compute_clause_attractor_poles=Mock(return_value=[self.native]),
            _transmit_temporal_vector=lambda value: (
                transmit_calls.append(value.detach().clone()),
                torch.nn.functional.normalize(value, dim=0),
            )[1],
            _require_life=lambda: SimpleNamespace(hippo=None),
            _single_tick_cortical_step=lambda value, **options: (
                prep_inputs.append(value.detach().clone()), output)[1],
            last_cortical_trajectory_trace=[],
        )

        def capture_prepare(q_vec, clause_poles=None, **options):
            return Organism._prepare_language_sequence(core, q_vec, clause_poles, **options)

        core._prepare_language_sequence = capture_prepare
        q_raw = torch.randn(64)
        q_vec, poles, first = Organism._prepare_language_query(
            core, "a prompt", q_raw, fast=True, query_preparation_mode="consistent")
        self.assertEqual(core.compute_clause_attractor_poles.call_count, 1)
        self.assertEqual(len(transmit_calls), 1)
        self.assertEqual(len(prep_inputs), 2)
        self.assertTrue(torch.equal(prep_inputs[0], q_vec))
        self.assertTrue(torch.equal(prep_inputs[1], torch.nn.functional.normalize(
            torch.roll(q_vec, shifts=1, dims=-1), p=2, dim=-1)))
        self.assertIs(first, output)
        self.assertIs(poles[0], self.native)


    @unittest.skipIf(_RUNNER is None, "Optional historical V7 runner not present in this checkout")
    def test_runtime_trace_allows_native_transmissions_and_checks_ordered_transmission(self):
        native = self.native.numpy().copy()
        chosen = self.chosen.numpy().copy()
        ordered = np.random.default_rng(819).normal(size=64)
        ordered /= np.linalg.norm(ordered)
        native_motor = torch.nn.functional.normalize(torch.roll(torch.from_numpy(native), 1), dim=0).numpy()
        chosen_motor = torch.nn.functional.normalize(torch.roll(torch.from_numpy(chosen), 1), dim=0).numpy()
        native_transmissions = [np.arange(64, dtype=float), np.arange(64, dtype=float) + 2.0]
        _RUNNER.validate_query_preparation_trace(
            "legacy", ["transmit", "transmit", "prep", "prep", "transmit"],
            [*native_transmissions, ordered], [native, native_motor], native, chosen, ordered)
        _RUNNER.validate_query_preparation_trace(
            "consistent", ["transmit", "transmit", "transmit", "prep", "prep"],
            [*native_transmissions, ordered], [chosen, chosen_motor], native, chosen, ordered)

    @unittest.skipIf(_RUNNER is None, "Optional historical V7 runner not present in this checkout")
    def test_runtime_trace_rejects_ordered_transmission_on_wrong_side_of_prep(self):
        native = self.native.numpy().copy()
        chosen = self.chosen.numpy().copy()
        ordered = np.random.default_rng(820).normal(size=64)
        ordered /= np.linalg.norm(ordered)
        native_motor = torch.nn.functional.normalize(torch.roll(torch.from_numpy(native), 1), dim=0).numpy()
        inputs = [np.arange(64, dtype=float), np.arange(64, dtype=float) + 2.0, ordered]
        with self.assertRaisesRegex(RuntimeError, "must follow native preparation"):
            _RUNNER.validate_query_preparation_trace(
                "legacy", ["transmit", "transmit", "transmit", "prep", "prep"],
                inputs, [native, native_motor], native, chosen, ordered)

    @unittest.skipIf(_RUNNER is None, "Optional historical V7 runner not present in this checkout")
    def test_json_safe_preserves_numpy_query_telemetry_as_serializable_lists(self):
        value = {"query": {"native_pole": np.asarray([0.25, -0.5], dtype=np.float32)},
                 "ids": np.asarray([7, 11], dtype=np.int64), "count": np.int64(2)}
        converted = _RUNNER.json_safe(value)
        encoded = __import__("json").dumps(converted, allow_nan=False)
        self.assertIn("native_pole", encoded)
        self.assertEqual(converted["query"]["native_pole"], [0.25, -0.5])
        self.assertEqual(converted["ids"], [7, 11])
        self.assertEqual(converted["count"], 2)


if __name__ == "__main__":
    unittest.main()
