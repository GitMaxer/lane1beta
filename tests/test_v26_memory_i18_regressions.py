from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus, NoveltyArbiter
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus


def _dht_with_connected_episodes(order: tuple[int, int]) -> SBCVSAShardedHippocampus:
    dht = SBCVSAShardedHippocampus(
        n_shards=1, n_blocks=4, block_len=8, shard_capacity=8,
        n_lsh_buckets=4, seed=7)
    for episode_id in order:
        dht.episodes_vsa[episode_id] = ((), 1.0)
        dht.ppr_adj[episode_id] = {}
    dht.ppr_adj[101][202] = 0.9
    dht.ppr_adj[202][101] = 0.9
    return dht


def test_unseeded_ppr_does_not_start_from_first_stored_episode():
    first_order = _dht_with_connected_episodes((101, 202))
    reverse_order = _dht_with_connected_episodes((202, 101))

    first = first_order.ppr_associative_recall(top_k=5)
    reverse = reverse_order.ppr_associative_recall(top_k=5)

    for result in (first, reverse):
        assert result["status"] == "no_seed"
        assert result["ranked_episode_ids"] == []
        assert result["ranked_scores"] == []
        assert result["concept_chain"] == []
        assert result["multi_hop_chain_ids"] == []
        assert result["iterations"] == 0


def test_explicit_ppr_seed_still_propagates_over_episode_graph():
    dht = _dht_with_connected_episodes((101, 202))

    result = dht.ppr_associative_recall(seed_episode_ids=[101], top_k=5)

    assert result["status"] == "seeded"
    assert 101 in result["ranked_episode_ids"]
    assert 202 in result["ranked_episode_ids"]


def test_contextual_replay_does_not_replay_arbitrary_episodes_without_a_seed():
    dht = _dht_with_connected_episodes((101, 202))
    gamma_before = dht.gamma_tick_counter

    result = dht.route_contextual_replay()

    assert result["ppr_status"] == "no_seed"
    assert result["replayed_episode_sequence"] == []
    assert result["replayed_episode_count"] == 0
    assert result["silent_period_compute_saving"] is None
    assert dht.gamma_tick_counter == gamma_before


def test_dg_similarity_does_not_reward_shared_inactive_sampled_coordinates():
    dht = SBCVSAShardedHippocampus(n_shards=4, n_blocks=16, block_len=64, seed=9)
    dg_a = torch.zeros(1, 256)
    dg_b = torch.zeros(1, 256)
    # These are the first two DG coordinates sampled by vector_to_block_code.
    dg_a[0, 13] = 1.0
    dg_b[0, 30] = 1.0
    code_a = dht.vector_to_block_code(dg_a, shard_idx=1)
    code_b = dht.vector_to_block_code(dg_b, shard_idx=1)

    # Plain equality rewards the 15/16 shared inactive baseline; sparse Jaccard
    # sees disjoint active support and correctly gives no positive evidence.
    assert dht.block_similarity(code_a, code_b) > 0.8
    assert dht.block_similarity(code_a, code_b, sparse_activity=True) == 0.0
    assert dht.block_similarity(code_a, code_a, sparse_activity=True) == 1.0


def test_dg_sparse_similarity_is_used_by_store_and_retrieval_paths():
    dht = SBCVSAShardedHippocampus(n_shards=4, n_blocks=16, block_len=64, seed=11)
    codes = [dht.vector_to_block_code(torch.ones(1, 16), shard_idx=i)
             for i in range(4)]
    observed_flags: list[bool] = []
    original = dht.block_similarity

    def observed_similarity(code_a, code_b, *, sparse_activity=False):
        observed_flags.append(bool(sparse_activity))
        return original(code_a, code_b, sparse_activity=sparse_activity)

    dht.block_similarity = observed_similarity
    dht.store_composite_episode(codes)
    dht.store_composite_episode(codes)
    dht.retrieve_multiprobe(codes, ca1_mismatch=0.1, top_k=2)

    assert observed_flags
    assert True in observed_flags
    assert False in observed_flags


def test_verifier_exposes_ec_similarity_semantics_and_legacy_alias():
    cfg = HippocampusCfg(n_ec=16, n_dg=48, n_ca3=64)
    dual = DualHippocampus(cfg, input_dim=16, seed=3)
    query = torch.arange(1, 17, dtype=torch.float32).reshape(1, -1)
    dual.episodic.episodes.append((query.clone(), torch.zeros(1, 48),
                                  torch.zeros(1, 64), 0.0, 0.0))

    result = dual.verify(query)

    assert result["ec_similarity"] == pytest.approx(1.0)
    assert result["resonance"] == pytest.approx(result["ec_similarity"])
    assert result["similarity_semantics"] == "max_cosine_similarity_over_stored_ec"
    assert result["ppr_status"] == "no_seed"
    assert dual._resonance(query) == pytest.approx(dual._ec_similarity(query))


def test_arbiter_accepts_explicit_ec_similarity_without_changing_legacy_scores():
    arbiter = NoveltyArbiter()

    legacy = arbiter.decide(resonance=0.8, mismatch=0.1)
    explicit = arbiter.decide(ec_similarity=0.8, mismatch=0.1)

    assert explicit == legacy
    assert explicit.ec_similarity == pytest.approx(0.8)
    assert explicit.similarity_semantics == "max_cosine_similarity_over_stored_ec"
    with pytest.raises(ValueError, match="either legacy resonance or ec_similarity"):
        arbiter.decide(resonance=0.8, ec_similarity=0.8)
