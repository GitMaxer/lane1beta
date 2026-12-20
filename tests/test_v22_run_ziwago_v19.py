from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_ziwago_v19 as runner
from ziwago.organism_core import ZiwagoOrganism


class _AcceptanceAssistant:
    def __init__(self):
        self.genesis = SimpleNamespace(
            authority=SimpleNamespace(records=[]),
            document_ranker=object(),
            document_ranker_metadata={},
        )
        self.organism = SimpleNamespace(language_memory_records=[])

    @contextmanager
    def evaluation_context(self):
        yield


def test_open_book_acceptance_enforces_ranker_identity_ledger():
    assistant = _AcceptanceAssistant()
    cases = [{"family_id": "heldout", "prompt": "question"}]

    with pytest.raises(ValueError, match="complete selected-identity ledger"):
        runner.evaluate_frozen_acceptance(assistant, [], cases, "open_book")


def test_progress_json_replace_failure_preserves_previous_file(tmp_path):
    progress = tmp_path / "progress.json"
    progress.write_text('{"stage":"previous"}', encoding="utf-8")

    with mock.patch.object(runner.os, "replace", side_effect=OSError("replace failed")):
        with pytest.raises(OSError, match="replace failed"):
            runner._write_json_atomic(progress, {"stage": "next"})

    assert progress.read_text(encoding="utf-8") == '{"stage":"previous"}'
    assert list(tmp_path.iterdir()) == [progress]


@pytest.mark.parametrize(
    ("version", "filename"),
    [(19, "ziwago_v19_0_accepted.pt"), (20, "ziwago_v20_0_accepted.pt")],
)
def test_accepted_checkpoint_path_matches_runtime_version(tmp_path, version, filename):
    assert runner._accepted_checkpoint_path(tmp_path, version) == (
        tmp_path / "checkpoints" / filename
    )


def test_accepted_checkpoint_path_rejects_unknown_runtime(tmp_path):
    with pytest.raises(ValueError, match="Unsupported runtime"):
        runner._accepted_checkpoint_path(tmp_path, 21)


@pytest.mark.parametrize(
    ("grammar_coherent", "bcm_gate_open", "source_grounded"),
    [(True, True, True), (False, True, False), (True, False, False), (False, False, True)],
)
def test_training_admission_diagnostics_never_filter_structurally_valid_rows(
        grammar_coherent, bcm_gate_open, source_grounded):
    decision = runner._training_admission(
        [10], [11, 12], eos_token_id=50256, max_pos=1024,
        grammar_coherent=grammar_coherent, bcm_gate_open=bcm_gate_open,
        source_grounded=source_grounded)

    assert decision["admitted"] is True
    assert decision["structural_rejection_reason"] is None
    assert decision["diagnostics"] == {
        "grammar_coherent": grammar_coherent,
        "bcm_gate_open": bcm_gate_open,
        "source_grounded_before_ingest": source_grounded,
    }


@pytest.mark.parametrize(
    ("q_ids", "r_ids", "reason"),
    [([], [11, 12], "empty_prompt"), ([10], [11], "response_length_out_of_range"),
     ([10], [11, 50256], "embedded_eos"), ([10], [11, 12, 13, 14], "response_length_out_of_range")],
)
def test_training_admission_still_rejects_only_invalid_structure(q_ids, r_ids, reason):
    decision = runner._training_admission(q_ids, r_ids, eos_token_id=50256, max_pos=4)

    assert decision["admitted"] is False
    assert decision["structural_rejection_reason"] == reason


def test_teaching_trains_even_when_grammar_bcm_and_grounding_diagnostics_fail():
    class _Authority:
        records = []

        def ground(self, *_args):
            return {"grounded": False}

        def add_record(self, *_args, **kwargs):
            record = {"record_id": "observed-record", "status": kwargs.get("status")}
            self.records.append(record)
            return record

    class _Organism:
        CONTENT_STOP = set()

        def __init__(self):
            self.dendritic_plateau_readout = SimpleNamespace(
                _compute_cortical_sdr2048=lambda *_args, **_kwargs: [0.0])
            self.training_calls = 0

        def encode_text(self, _text):
            return [1, 2, 3]

        def decode_token(self, _token):
            return "word"

        def train_wave_with_neuromodulator_reward(self, *_args, **_kwargs):
            self.training_calls += 1

        def compute_stimulus_vec64(self, _ids):
            return [0.0] * 64

    authority = _Authority()
    organism = _Organism()
    assistant = runner.ZiwagoBiologicalSNNAssistant.__new__(
        runner.ZiwagoBiologicalSNNAssistant)
    assistant.genesis = SimpleNamespace(
        evaluation_depth=0, authority=authority,
        world_graph=SimpleNamespace(
            extract_and_consolidate_sentence=lambda *_args, **_kwargs: []))
    assistant.organism = organism
    assistant.bcm_gate = SimpleNamespace(
        evaluate_neuromodulatory_gate=lambda *_args, **_kwargs: {"accepted": False})

    result = assistant.teach_multi_sentence_episode(
        "A useful test sentence.", source="external-corpus", waves=1)

    assert result["sentences_imprinted"] == 1
    assert organism.training_calls == 1
    assert authority.records[0]["status"] == "observed"
    assert result["training_diagnostics"]["bcm_gate_would_close"] == 1
    assert result["training_diagnostics"]["source_unsupported_before_ingest"] == 1


def test_genesis_evaluation_depth_is_balanced_when_snapshot_creation_fails():
    assistant = ZiwagoOrganism.__new__(ZiwagoOrganism)
    assistant.evaluation_depth = 0

    def fail_snapshot():
        raise RuntimeError("snapshot failed")

    assistant.export_v19_state = fail_snapshot
    with pytest.raises(RuntimeError, match="snapshot failed"):
        with assistant.evaluation_context():
            pass

    assert assistant.evaluation_depth == 0


def test_genesis_evaluation_rolls_back_if_inner_transaction_cannot_enter():
    from contextlib import contextmanager

    assistant = ZiwagoOrganism.__new__(ZiwagoOrganism)
    assistant.evaluation_depth = 0
    assistant.export_v19_state = lambda: {"marker": 1}
    restored = []
    assistant.load_v19_state = lambda state: restored.append(state)

    @contextmanager
    def fail_enter():
        raise RuntimeError("inner transaction failed")
        yield

    assistant.core_organism = SimpleNamespace(evaluation_context=fail_enter)
    with pytest.raises(RuntimeError, match="inner transaction failed"):
        with assistant.evaluation_context():
            pass

    assert restored == [{"marker": 1}]
    assert assistant.evaluation_depth == 0


def test_genesis_response_forwards_generation_options():
    assistant = ZiwagoOrganism.__new__(ZiwagoOrganism)
    seen = {}
    assistant.generate_response = lambda text, max_tokens=64, **kwargs: seen.update(
        text=text, max_tokens=max_tokens, **kwargs) or {"ok": True}

    result = assistant.generate_genesis_response(
        "prompt", max_tokens=12, enable_multi_hop=True,
        enable_active_inference=True, enable_episode_chain=True,
        role_filler_bindings={"SUBJ": "Alice"})

    assert result == {"ok": True}
    assert seen == {"text": "prompt", "max_tokens": 12,
                    "enable_multi_hop": True,
                    "enable_active_inference": True,
                    "enable_episode_chain": True,
                    "role_filler_bindings": {"SUBJ": "Alice"}}
