"""Current-main detached, ordered CSR recurrence and native public PPR parity."""
import random
from collections import Counter

import pytest

from tools.probes.cam_research.csr_ppr_reference import (
    compile_native, compile_rows, exact_witness, propagate, scalar_reference,
)
from test_nightlab_11_ppr_exact import _graph, _sha, _reference_episode


@pytest.mark.parametrize("seed", range(32))
def test_exact_ordered_fp64_scores_and_first_parent(seed):
    rng = random.Random(seed)
    nodes = tuple(range(32 + seed % 2 * 16))
    rows = {}
    for i in nodes:
        ids = sorted(rng.sample(nodes, rng.randrange(9)))
        vals = [rng.random() ** 4 for _ in ids]
        total = sum(vals)
        rows[i] = [(j, v / total) for j, v in zip(ids, vals)] if total else []
    g = compile_rows(nodes, rows.__getitem__)
    p0 = {7: .3, 0: .2, 12: .499999, 2: 1e-6}
    for prune in (False, True):
        for alpha in (.05, .85, .95):
            for n in (1, 3, 8):
                r = scalar_reference(g, p0, alpha, n, prune=prune)
                for strategy in ("first_sort", "first_scatter"):
                    assert exact_witness(
                        propagate(g, p0, alpha, n, prune=prune, strategy=strategy), r)


def _public(scores, parents, p0, topk):
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:topk]
    path = []
    for eid, _ in ranked:
        if eid in p0 or eid not in parents:
            continue
        chain = [eid]
        cur = eid
        while cur in parents and parents[cur] != cur:
            cur = parents[cur]
            chain.append(cur)
        if cur not in p0:
            continue
        candidate = list(reversed(chain))[:8]
        if not path:
            path = candidate
        if len(candidate) >= 3:
            path = candidate
            break
    return [i for i, _ in ranked], [round(float(v), 5) for _, v in ranked], path


@pytest.mark.parametrize("n", [1, 3, 15, 30])
def test_current_native_public_read_parity_and_owner_immutability(n):
    owner = _graph()
    seeds = [0, 3, 0]
    c = Counter(seeds)
    p0 = {i: v / len(seeds) for i, v in sorted(c.items())}
    for change in range(3):
        before = _sha(owner)
        graph = compile_native(owner)["episode"]
        for alpha in (.05, .85, .95):
            raw = scalar_reference(graph, p0, alpha, n, prune=True)
            for strategy in ("first_sort", "first_scatter"):
                out = propagate(graph, p0, alpha, n, prune=True, strategy=strategy)
                assert exact_witness(out, raw)
                expected = _public(out[0], out[1], p0, 64)
                actual = owner.ppr_associative_recall(seed_episode_ids=seeds,
                    max_iters=n, top_k=64, damping=alpha)
                assert (actual["ranked_episode_ids"], actual["ranked_scores"],
                        actual["multi_hop_chain_ids"]) == expected
                assert expected == _reference_episode(owner, seeds, alpha, n, 64)
        assert _sha(owner) == before
        # Always recompile, including actual extreme finite edge and eviction.
        if change == 0:
            owner.link_episodes(0, 15, 1e308, bidirectional=False)
            owner.link_episodes(0, 16, 1e308, bidirectional=False)
        elif change == 1:
            owner._evict_episode(16)
