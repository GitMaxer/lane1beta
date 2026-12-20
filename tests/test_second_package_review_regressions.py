from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ziwago.organism.sleep import execute_sws_synaptic_homeostasis_and_pruning
from ziwago.organism.verified import SourceGroundingAuthority, stable_hash


def test_sws_checks_ca3_alignment_before_mutating_any_weights():
    readout = SimpleNamespace(
        w_dend_out=torch.full((2, 2), 0.2),
        w_ca3_attractors=torch.arange(8, dtype=torch.float32).reshape(2, 4),
        w_ca3_sdr=torch.zeros((1, 4)),
        w_ca3_salience=torch.tensor([0.1, 0.9]),
    )
    original = readout.w_dend_out.clone()

    with pytest.raises(ValueError, match="row counts must match"):
        execute_sws_synaptic_homeostasis_and_pruning(
            SimpleNamespace(dendritic_plateau_readout=readout))

    assert torch.equal(readout.w_dend_out, original)


@pytest.mark.parametrize("factor", [0.0, -0.1, 1.01, float("nan"), float("inf")])
def test_sws_rejects_invalid_downscale_factor(factor):
    with pytest.raises((TypeError, ValueError)):
        execute_sws_synaptic_homeostasis_and_pruning(object(), factor)


def test_sws_reorders_all_ca3_rows_by_salience():
    readout = SimpleNamespace(
        w_dend_out=torch.full((2, 2), 0.2),
        w_ca3_attractors=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        w_ca3_sdr=torch.tensor([[10.0], [20.0]]),
        w_ca3_salience=torch.tensor([0.1, 0.9]),
    )

    report = execute_sws_synaptic_homeostasis_and_pruning(
        SimpleNamespace(dendritic_plateau_readout=readout), downscale_factor=0.99)

    assert report["ca3_poles_sorted"] == 2
    assert torch.equal(readout.w_ca3_sdr[:, 0], torch.tensor([20.0, 10.0]))
    assert torch.equal(readout.w_ca3_salience, torch.tensor([0.9, 0.1]))


def test_stable_hash_supports_tensor_path_and_datetime_provenance():
    provenance = {
        "embedding": torch.tensor([[1.0, 2.0]], dtype=torch.float32),
        "source_path": Path("corpus/source.jsonl"),
        "observed_at": datetime(2026, 11, 21, tzinfo=timezone.utc),
    }

    first = stable_hash(provenance)
    second = stable_hash(provenance)

    assert first == second
    assert len(first) == 64
    assert first != stable_hash({**provenance, "embedding": provenance["embedding"].double()})


def test_duplicate_grounding_record_can_be_promoted_but_not_unquarantined():
    authority = SourceGroundingAuthority(organism=None, world_graph=None)
    first = authority.add_record("Question?", "Answer.", "source", status="asserted")
    promoted = authority.add_record("Question?", "Answer.", "source", status="verified")

    assert promoted is first
    assert first["status"] == "verified"

    first["status"] = "quarantined"
    still_quarantined = authority.add_record(
        "Question?", "Answer.", "source", status="verified")
    assert still_quarantined["status"] == "quarantined"


def test_observed_training_record_cannot_ground_itself():
    graph = SimpleNamespace(ground_response=lambda *_args: {
        "grounded": False, "semantic_closure_score": 0.0, "disputed_edge_ids": []})
    authority = SourceGroundingAuthority(organism=None, world_graph=graph)
    authority.add_record("What is the fact?", "The fact is blue.", "corpus",
                         status="observed")

    result = authority.ground("What is the fact?", "The fact is blue.")

    assert result["grounded"] is False
    assert result["sources"] == []
    assert result["reasons"] == ["A clause has no source-supported assertion."]
