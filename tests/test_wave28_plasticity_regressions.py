"""CPU regressions for verified longevity, replay admission, and cue parity defects."""
from types import SimpleNamespace

import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse, SCAFFOLD_HARD, SCAFFOLD_PLASTIC
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.scco.replay_qualification import qualified_capture


def _scaffold_synapse():
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1.0, sign="exc"), seed=31)
    syn.enable_scaffold = True
    syn.scaffold_state.fill_(SCAFFOLD_PLASTIC)
    syn.scaffold_state[0, 2] = SCAFFOLD_HARD
    syn.pinned_block_mask = torch.zeros_like(syn.mask)
    syn.pinned_block_mask[1, 1] = True
    syn.mask[1, 2] = False
    syn.w_slow.fill_(0.3)
    syn.w_fast.fill_(0.2)
    syn.tag.fill_(0.8)
    syn.tag[1, 0] = 0.0
    syn.si_omega.zero_()
    syn.si_importance.zero_()
    initial = torch.tensor([[32767, 32766, 4], [3, 5, 6]], dtype=torch.int16)
    syn.replay_captures.copy_(initial)
    syn.sleep_cycles_survived.copy_(initial)
    return syn, initial


@pytest.mark.parametrize("capture", ["native", "qualified", "sws"])
def test_lifetime_counters_saturate_before_int16_addition(capture):
    syn, initial = _scaffold_synapse()
    cue = torch.ones(3)
    if capture == "native":
        assert syn.consolidate_tagged(cue, factor=0.1) == 2
    elif capture == "qualified":
        assert qualified_capture(syn, cue, 0.1, return_stats=False) == 2
    else:
        syn.consolidate(factor=0.1, replay_x=cue)
    expected = initial.clone()
    expected[0, :2] = 32767
    assert syn.replay_captures.dtype == torch.int16
    torch.testing.assert_close(syn.replay_captures, expected, rtol=0, atol=0)
    # Native/qualified capture are not full sleep cycles. Ordinary consolidation
    # still increments every connected contact, even pinned/hard ones, but not
    # a disconnected contact. This is the pre-existing eligibility policy.
    if capture == "sws":
        expected = (initial.int() + syn.mask.int()).clamp_max(32767).short()
    else:
        expected = initial
    assert syn.sleep_cycles_survived.dtype == torch.int16
    torch.testing.assert_close(syn.sleep_cycles_survived, expected, rtol=0, atol=0)


@pytest.mark.parametrize("cue,factor", [
    (torch.tensor([float("nan"), 0.0, 0.0]), 0.1),
    (torch.tensor([float("inf"), 0.0, 0.0]), 0.1),
    (torch.tensor([float("-inf"), 0.0, 0.0]), 0.1),
    (torch.ones(3), float("nan")),
    (torch.ones(3), float("inf")),
    (torch.ones(3), float("-inf")),
    (torch.ones(2), 0.1),
    ([1.0, 0.0, 0.0], 0.1),
    (torch.tensor([float("nan"), 0.0, 0.0]), 0.0),
])
def test_tagged_capture_rejects_malformed_input_without_state_changes(cue, factor):
    syn, _ = _scaffold_synapse()
    before = data_sha256(export_runtime_tree(syn))
    rng = torch.random.get_rng_state().clone()
    with pytest.raises(ValueError):
        syn.consolidate_tagged(cue, factor=factor)
    assert data_sha256(export_runtime_tree(syn)) == before
    assert torch.equal(torch.random.get_rng_state(), rng)


@pytest.mark.parametrize("kind", ["tensor", "mapping"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scores,expected_ids", [
    ([1., 0., 0., 0.], [0, 1]),
    ([1., float("nan"), 0., 0.], [0, 2]),
    ([1., float("inf"), float("-inf"), 0.], [0, 3]),
    ([1., float("nan"), float("inf"), float("-inf")], [0]),
    ([float("nan"), 0., 0., 0.], []),
    ([float("nan"), float("inf"), float("-inf"), float("nan")], []),
    ([0., 0., 0., 0.], []),
])
def test_pre_mesh_score_context_stable_cutoff_and_finite_policy(kind, reverse, scores, expected_ids):
    vectors = torch.eye(4)
    receiver = SimpleNamespace(get_vec64=lambda token_id: vectors[token_id])
    items = list(enumerate(scores))
    if reverse:
        items.reverse()
    ids = [token for token, _ in items]
    evidence = dict(items) if kind == "mapping" else torch.tensor([score for _, score in items])
    result = ZiwagoPureSynapticDialogueOrganismV14._language_score_context(
        receiver, ids, evidence, torch.zeros(4), top_k=2)
    assert torch.isfinite(result).all()
    assert result.nonzero().flatten().tolist() == expected_ids
    if expected_ids:
        values = torch.tensor([scores[token] for token in expected_ids])
        weights = torch.softmax(values, 0)
        expected = (vectors[expected_ids].T @ (weights / weights.sum()))
        expected = torch.nn.functional.normalize(expected, dim=0)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_pre_mesh_score_context_rejects_invalid_shape():
    receiver = SimpleNamespace(get_vec64=lambda token_id: torch.ones(4))
    result = ZiwagoPureSynapticDialogueOrganismV14._language_score_context(
        receiver, [1, 2, 3], torch.tensor([1., 2.]), torch.zeros(4))
    assert torch.count_nonzero(result) == 0


@pytest.mark.parametrize("top_k", [0, 1, 2, 4, 8, 24])
def test_pre_mesh_bounded_selection_matches_lexicographic_reference(top_k):
    g = torch.Generator().manual_seed(7171)
    vectors = torch.eye(24)
    receiver = SimpleNamespace(get_vec64=lambda token_id: vectors[token_id])
    for _ in range(10):
        raw = torch.randint(-2, 3, (24,), generator=g).float()
        raw[torch.randint(0, 24, (5,), generator=g)] = float('nan')
        ids = torch.randperm(24, generator=g).tolist()
        ranked = sorted((i for i in ids if torch.isfinite(raw[i])),
                        key=lambda i: (-float(raw[i]), i))[:max(1, top_k)]
        result = ZiwagoPureSynapticDialogueOrganismV14._language_score_context(
            receiver, ids, raw[ids], torch.zeros(24), top_k=top_k)
        assert result.nonzero().flatten().tolist() == sorted(ranked)
        expected = torch.softmax(raw[ranked], dim=0)
        expected = (vectors[ranked].T @ (expected / expected.sum()))
        expected = torch.nn.functional.normalize(expected, dim=0)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
