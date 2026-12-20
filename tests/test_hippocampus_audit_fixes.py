from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.memory.hippocampus import Hippocampus, SBCVSAShardedHippocampus


def _tiny_cfg() -> HippocampusCfg:
    return HippocampusCfg(n_ec=16, n_dg=48, n_ca3=64)


def _stored_codes(dht: SBCVSAShardedHippocampus, seed: int):
    x = torch.randn(32, generator=torch.Generator().manual_seed(seed))
    return [dht.vector_to_block_code(x * (1.0 + 0.01 * i), shard_idx=i)
            for i in range(dht.n_shards)]


def test_total_capacity_reports_unique_episode_limit_not_shard_memberships():
    dht = SBCVSAShardedHippocampus(
        n_shards=4, n_blocks=16, block_len=64, shard_capacity=7, seed=3
    )
    assert dht.total_capacity() == 7
    assert dht.capacity_expansion_factor(flat_baseline=1) == 7.0
    standard = SBCVSAShardedHippocampus(shard_capacity=9600, seed=3)
    assert standard.capacity_expansion_factor(flat_baseline=256) == 37.5


def test_retrieval_speedup_is_none_when_no_bucket_records_are_inspected():
    dht = SBCVSAShardedHippocampus(
        n_shards=4, n_blocks=16, block_len=64, shard_capacity=8, seed=4
    )
    stored = _stored_codes(dht, seed=11)
    dht.store_composite_episode(stored)

    # At the low-mismatch setting only each query's primary bucket is probed.
    # Pick one whose primary buckets are all empty.
    query = []
    for shard_idx in range(dht.n_shards):
        q = tuple((i * 7 + shard_idx * 3) % dht.block_len
                  for i in range(dht.n_blocks))
        while dht._lsh_bucket(q) in dht.shard_buckets[shard_idx]:
            q = tuple((value + 1) % dht.block_len for value in q)
        query.append(q)

    result = dht.retrieve_multiprobe(query, ca1_mismatch=0.0)
    assert result["flat_scan_records"] == dht.n_shards
    assert result["inspected_records"] == 0
    assert result["speedup_vs_flat_scan"] is None


def test_silent_compute_saving_cannot_exceed_full_index_scan():
    dht = SBCVSAShardedHippocampus(
        n_shards=4, n_blocks=16, block_len=64, shard_capacity=8, seed=5
    )
    codes = _stored_codes(dht, seed=19)
    # Repeated codes create primary and secondary bucket memberships, which
    # are both included in index_size() and must bound the inspected subset.
    for _ in range(4):
        dht.store_composite_episode(codes)
    out = dht.route_contextual_replay(query_slot_codes=codes)
    assert 0.0 <= out["silent_period_compute_saving"] <= 1.0
    assert out["silent_compute_records_inspected"] <= out["silent_compute_records_full_sweep"]


def test_evict_only_decrements_shards_where_episode_rows_were_removed():
    dht = SBCVSAShardedHippocampus(
        n_shards=4, n_blocks=16, block_len=64, shard_capacity=8, seed=6
    )
    for seed in (21, 22, 23):
        dht.store_composite_episode(_stored_codes(dht, seed))

    episode_id = 1
    codes = dht.episode_slot_codes[episode_id]
    shard_idx = 1
    code = codes[shard_idx]
    bucket_ids = {
        dht._lsh_bucket(code),
        (code[4] * 131 + code[5] * 37 + code[6] * 7 + code[7]) % dht.n_lsh_buckets,
    }
    shard = dht.shard_buckets[shard_idx]
    for bucket_id in bucket_ids:
        if bucket_id in shard:
            shard[bucket_id] = [row for row in shard[bucket_id] if row[0] != episode_id]
            if not shard[bucket_id]:
                del shard[bucket_id]
    # Simulate a shard row that was already removed by a partial repair.
    dht.shard_counts[shard_idx] -= 1

    dht._evict_episode(episode_id)
    assert dht.shard_counts == [2, 2, 2, 2]


def test_batched_resonance_matches_pairwise_cosine_for_legacy_widths():
    dual = DualHippocampus(_tiny_cfg(), input_dim=16, seed=9)
    episodes = [
        (torch.tensor([[1.0, 2.0, 0.0]]),),
        (torch.tensor([1.0, -1.0]),),
        (torch.zeros(1, 16),),
    ]
    dual.episodic.episodes = episodes
    query = torch.tensor([[1.0, 2.0, 1.0, -4.0]])
    expected = max(0.0, *(dual._cosine(query, episode[0]) for episode in episodes))
    assert dual._resonance(query) == pytest.approx(expected, abs=1e-6)


def test_direct_verify_computes_dg_once_even_when_next_prediction_is_enabled():
    dual = DualHippocampus(_tiny_cfg(), input_dim=16, seed=10)
    dual.episodic.n_stored = 1
    calls = 0
    original = dual.episodic.dg_code

    def counted_dg_code(ec, **kwargs):
        nonlocal calls
        calls += 1
        return original(ec, **kwargs)

    dual.episodic.dg_code = counted_dg_code
    dual.verify(torch.randn(1, 16))
    assert calls == 1


def test_semantic_bridge_vectorization_preserves_threshold_and_directional_gains():
    hippo = Hippocampus(_tiny_cfg(), seed=10)
    hippo.w_semantic_graph.zero_()
    trace = torch.zeros(hippo.n_concepts)
    trace[1] = 0.5
    trace[2] = 0.2  # below the activation threshold
    hippo._strengthen_semantic_bridges(
        0, trace, threshold=0.3, gain=0.08, reverse_gain=0.75, salience=1.5
    )
    assert hippo.w_semantic_graph[0, 1].item() == pytest.approx(0.06)
    assert hippo.w_semantic_graph[1, 0].item() == pytest.approx(0.045)
    assert hippo.w_semantic_graph[0, 2].item() == 0.0
    assert hippo.w_semantic_graph[2, 0].item() == 0.0

