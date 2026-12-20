#!/usr/bin/env python3
"""Compare REM-selected EC pairs with shuffled nulls from a real checkpoint.

The checkpoint is opened with weights-only, read-only mmap. This probe does not
restore an organism, mutate tensors, or write back to the checkpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_attributes(node: dict, suffix: str) -> dict:
    tag = str(node.get("__object__", ""))
    if not tag.endswith(suffix):
        raise ValueError(f"expected runtime object ending with {suffix!r}, got {tag!r}")
    attrs = node.get("attributes")
    if not isinstance(attrs, dict):
        raise ValueError(f"runtime object {tag!r} has no attribute map")
    return attrs


def sequence_items(node):
    if isinstance(node, list):
        return node
    if isinstance(node, dict) and "__sequence__" in node:
        return node.get("items", [])
    return []


def extract_hippocampus(payload: dict):
    runtime = payload["core_runtime_state"]
    organism = runtime.get("organism")
    if isinstance(organism, dict) and "values" in organism:
        values = sequence_items(organism["values"])
        life_node = values[0]
    else:
        # Older v20 candidates exported life as a field under core.
        life_node = runtime.get("core", {}).get("life")
    if not isinstance(life_node, dict):
        raise ValueError(f"checkpoint runtime has no serialized life object; keys={list(runtime)}")
    life_attrs = object_attributes(life_node, ":IntegratedOrganism")
    hippo_attrs = object_attributes(life_attrs["hippo"], ":DualHippocampus")
    episodic_attrs = object_attributes(hippo_attrs["episodic"], ":Hippocampus")
    episodes = sequence_items(episodic_attrs["episodes"])
    epochs = list(episodic_attrs.get("episode_epochs", []))
    while len(epochs) < len(episodes):
        epochs.append(0)
    return episodes, epochs, episodic_attrs["w_concept"]


def as_episode(row) -> tuple[torch.Tensor, float, float]:
    fields = sequence_items(row)
    if len(fields) < 5 or not isinstance(fields[0], torch.Tensor):
        raise ValueError("checkpoint contains an unsupported episode record")
    return fields[0], float(fields[3]), float(fields[4])


def concept_ids(episodes, w_concept: torch.Tensor) -> list[int]:
    result = []
    for row in episodes:
        ec, _, _ = as_episode(row)
        x = ec.detach().float().mean(0) if ec.dim() == 2 else ec.detach().float().flatten()
        x_norm = x / x.norm().clamp(min=1e-6)
        result.append(int((w_concept @ x_norm).argmax().item()))
    return result


def selected_pairs(episodes, epochs, concept_idx, order=None):
    """Mirror the pair selection and similarity calculation in rem_recombine."""
    if order is None:
        order = list(range(len(episodes)))
    rows = [episodes[idx] for idx in order]
    row_epochs = [int(epochs[idx]) for idx in order]
    row_concepts = [concept_idx[idx] for idx in order]
    valid = [i for i, row in enumerate(rows)
             if float(as_episode(row)[0].abs().mean().item()) > 1e-4]
    if len(valid) < 2:
        valid = list(range(len(rows)))
    fresh = [i for i in valid if row_epochs[i] == 0]
    old = [i for i in valid if row_epochs[i] >= 1]
    errors = [abs(as_episode(rows[i])[1]) + 0.5 * as_episode(rows[i])[2] for i in valid]
    error_tensor = torch.tensor(errors)
    top_k = min(len(valid), max(2, (len(valid) + 1) // 2))
    top_local = error_tensor.topk(top_k).indices.tolist()
    candidates = [valid[i] for i in top_local]
    if old:
        old_sorted = sorted(
            old,
            key=lambda idx: abs(as_episode(rows[idx])[1]) + 0.5 * as_episode(rows[idx])[2],
            reverse=True,
        )
        for idx in old_sorted[:max(2, top_k // 2)]:
            if idx not in candidates:
                candidates.append(idx)
    n_pairs = min(10, max(2, len(candidates)))
    pairs = []
    for pair_idx in range(n_pairs):
        if fresh and old and pair_idx % 2 == 0:
            i_a = fresh[pair_idx % len(fresh)]
            pool_b = old
        else:
            i_a = candidates[pair_idx % len(candidates)]
            pool_b = candidates
        err_i = as_episode(rows[i_a])[1]
        c_a = row_concepts[i_a]
        i_b = max(
            pool_b,
            key=lambda idx: (
                (20.0 if row_concepts[idx] != c_a else 0.0)
                + (12.0 if row_epochs[idx] != row_epochs[i_a] else 0.0)
                + abs(idx - i_a)
                + 0.5 * abs(as_episode(rows[idx])[1])
            ),
        )
        ec_a = as_episode(rows[i_a])[0].detach().float().flatten()
        ec_b = as_episode(rows[i_b])[0].detach().float().flatten()
        sim = float(F.cosine_similarity(ec_a[None, :], ec_b[None, :]).abs().item())
        pairs.append((order[i_a], order[i_b], sim))
    return pairs, len(valid), len(fresh), len(old)


def summarize(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "p05": ordered[max(0, int(0.05 * (len(ordered) - 1)))],
        "p95": ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))],
    }


def all_pair_similarity_metrics(ec_vectors: list[torch.Tensor], concepts: list[int],
                                epochs: list[int]) -> dict:
    """Measure every unique real-bank pair, independently of REM's selector."""
    if len(ec_vectors) < 2:
        return {"available": False, "episode_count": len(ec_vectors)}
    matrix = torch.stack(ec_vectors)
    normalized = F.normalize(matrix, p=2, dim=1, eps=1e-6)
    similarity = (normalized @ normalized.T).abs()
    pair_i, pair_j = torch.triu_indices(len(ec_vectors), len(ec_vectors), offset=1)
    values = similarity[pair_i, pair_j].tolist()
    groups = {
        "same_concept": [],
        "different_concept": [],
        "same_epoch": [],
        "different_epoch": [],
        "fresh_old": [],
    }
    for i, j, value in zip(pair_i.tolist(), pair_j.tolist(), values):
        (groups["same_concept"] if concepts[i] == concepts[j]
         else groups["different_concept"]).append(value)
        (groups["same_epoch"] if epochs[i] == epochs[j]
         else groups["different_epoch"]).append(value)
        if (epochs[i] == 0) != (epochs[j] == 0):
            groups["fresh_old"].append(value)
    return {
        "available": True,
        "pair_rule": "all unique unordered episode pairs; abs cosine; no REM selector",
        "episode_count": len(ec_vectors),
        "unique_pair_count": len(values),
        "all_pairs": summarize(values),
        "by_concept_relation": {
            key: summarize(group) if group else {"n": 0}
            for key, group in (("same_concept", groups["same_concept"]),
                               ("different_concept", groups["different_concept"]))
        },
        "by_epoch_relation": {
            key: summarize(group) if group else {"n": 0}
            for key, group in (("same_epoch", groups["same_epoch"]),
                               ("different_epoch", groups["different_epoch"]),
                               ("fresh_old", groups["fresh_old"]))
        },
    }


def response_token_set(row) -> frozenset[int]:
    fields = sequence_items(row)
    payload = fields[5] if len(fields) > 5 and isinstance(fields[5], dict) else {}
    target_ids = payload.get("target_ids", [])
    return frozenset(int(tid) for tid in target_ids if int(tid) != 50256)


def jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = 0.5 * (start + end - 1)
        for pos in range(start, end):
            ranks[order[pos]] = average
        start = end
    return ranks


def spearman(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    x, y = _average_ranks(left), _average_ranks(right)
    mx, my = statistics.mean(x), statistics.mean(y)
    covariance = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denom = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return covariance / denom if denom else 0.0


def response_predictability(episodes, ec_vectors, rng: random.Random,
                            permutations: int) -> dict:
    label_sets = [response_token_set(row) for row in episodes]
    indices = [index for index, labels in enumerate(label_sets) if labels]
    if len(indices) < 3:
        return {"available": False, "episodes_with_response_labels": len(indices)}

    all_pairs = [(a, b) for position, a in enumerate(indices) for b in indices[position + 1:]]
    pair_cosines = []
    pair_jaccards = []
    for a, b in all_pairs:
        pair_cosines.append(float(F.cosine_similarity(
            ec_vectors[a][None, :], ec_vectors[b][None, :]).abs().item()))
        pair_jaccards.append(jaccard(label_sets[a], label_sets[b]))
    observed_rho = spearman(pair_cosines, pair_jaccards)

    nearest_pairs = []
    for index in indices:
        neighbor = max(
            (candidate for candidate in indices if candidate != index),
            key=lambda candidate: float(F.cosine_similarity(
                ec_vectors[index][None, :], ec_vectors[candidate][None, :]).abs().item()),
        )
        nearest_pairs.append((index, neighbor))
    observed_knn = statistics.mean(jaccard(label_sets[a], label_sets[b])
                                   for a, b in nearest_pairs)

    random_neighbor_scores = []
    for _ in range(permutations):
        random_neighbor_scores.append(statistics.mean(
            jaccard(label_sets[index], label_sets[rng.choice([j for j in indices if j != index])])
            for index in indices))

    shuffled_rhos = []
    shuffled_knn = []
    for _ in range(permutations):
        permuted = list(label_sets)
        rng.shuffle(permuted)
        shuffled_pair_jaccards = [jaccard(permuted[a], permuted[b]) for a, b in all_pairs]
        shuffled_rhos.append(spearman(pair_cosines, shuffled_pair_jaccards))
        shuffled_knn.append(statistics.mean(
            jaccard(permuted[a], permuted[b]) for a, b in nearest_pairs))

    rho_p = (sum(value >= observed_rho for value in shuffled_rhos) + 1) / (permutations + 1)
    knn_p = (sum(value >= observed_knn for value in shuffled_knn) + 1) / (permutations + 1)
    return {
        "available": True,
        "label_source": "episode language_payload.target_ids excluding EOS",
        "episodes_with_response_labels": len(indices),
        "all_unselected_episode_pairs": len(all_pairs),
        "pairwise_abs_cosine_mean": statistics.mean(pair_cosines),
        "pairwise_response_token_jaccard_mean": statistics.mean(pair_jaccards),
        "all_pair_spearman_cosine_vs_response_overlap": observed_rho,
        "response_knn_leave_one_out_jaccard": observed_knn,
        "random_neighbor_jaccard_null": summarize(random_neighbor_scores),
        "permuted_response_labels_spearman_null": summarize(shuffled_rhos),
        "permuted_response_labels_knn_null": summarize(shuffled_knn),
        "spearman_upper_tail_empirical_p": rho_p,
        "knn_upper_tail_empirical_p": knn_p,
        "nearest_neighbor_pairs": [{"query_episode": a, "retrieved_episode": b,
                                     "response_jaccard": jaccard(label_sets[a], label_sets[b])}
                                    for a, b in nearest_pairs],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--report-similarity", type=float, default=0.1087,
                        help="Previously measured full-cycle rem_chimera_similarity.")
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--random-pair-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.permutations < 20 or args.random_pair_replicates < 20:
        parser.error("use at least 20 replicates for each null")

    started = time.perf_counter()
    checkpoint = args.checkpoint.resolve()
    observed_sha = sha256_file(checkpoint)
    expected_sha = args.expected_sha256.lower()
    if observed_sha != expected_sha:
        raise SystemExit(f"checkpoint SHA-256 mismatch: {observed_sha}")

    # Read-only tensors are only indexed or multiplied; no restoration hooks or
    # in-place operations are called on the mmap-backed storages.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    episodes, epochs, w_concept = extract_hippocampus(payload)
    concepts = concept_ids(episodes, w_concept)
    observed_pairs, valid_count, fresh_count, old_count = selected_pairs(
        episodes, epochs, concepts)
    observed = statistics.mean(pair[2] for pair in observed_pairs)
    canonical_selected = [tuple(sorted((a, b))) for a, b, _ in observed_pairs]
    selected_pair_counts = Counter(canonical_selected)

    rng = random.Random(args.seed)
    permutation_scores = []
    random_pair_scores = []
    n_pairs = len(observed_pairs)
    valid_indices = [idx for idx, row in enumerate(episodes)
                     if float(as_episode(row)[0].abs().mean().item()) > 1e-4]
    if len(valid_indices) < 2:
        valid_indices = list(range(len(episodes)))
    for _ in range(args.permutations):
        order = list(range(len(episodes)))
        rng.shuffle(order)
        shuffled_pairs, _, _, _ = selected_pairs(episodes, epochs, concepts, order)
        permutation_scores.append(statistics.mean(pair[2] for pair in shuffled_pairs))
    for _ in range(args.random_pair_replicates):
        sims = []
        for _pair in range(n_pairs):
            i_a, i_b = rng.sample(valid_indices, 2)
            ec_a = as_episode(episodes[i_a])[0].detach().float().flatten()
            ec_b = as_episode(episodes[i_b])[0].detach().float().flatten()
            sims.append(float(F.cosine_similarity(ec_a[None, :], ec_b[None, :]).abs().item()))
        random_pair_scores.append(statistics.mean(sims))
    cross_concept_pairs = [(a, b) for position, a in enumerate(valid_indices)
                           for b in valid_indices[position + 1:]
                           if concepts[a] != concepts[b]]
    different_concept_scores = []
    if cross_concept_pairs:
        for _ in range(args.random_pair_replicates):
            sims = []
            for _pair in range(n_pairs):
                i_a, i_b = rng.choice(cross_concept_pairs)
                ec_a = as_episode(episodes[i_a])[0].detach().float().flatten()
                ec_b = as_episode(episodes[i_b])[0].detach().float().flatten()
                sims.append(float(F.cosine_similarity(ec_a[None, :], ec_b[None, :]).abs().item()))
            different_concept_scores.append(statistics.mean(sims))

    ec_vectors = [as_episode(row)[0].detach().float().flatten() for row in episodes]
    all_pairs = all_pair_similarity_metrics(ec_vectors, concepts, epochs)
    response_metrics = response_predictability(
        episodes, ec_vectors, rng, max(args.permutations, args.random_pair_replicates))

    low_or_equal = sum(value <= observed for value in permutation_scores)
    high_or_equal = sum(value >= observed for value in permutation_scores)
    p_lower = (low_or_equal + 1) / (len(permutation_scores) + 1)
    p_upper = (high_or_equal + 1) / (len(permutation_scores) + 1)
    p_two_sided = min(1.0, 2.0 * min(p_lower, p_upper))
    result = {
        "schema": "ziwago.rem_real_episode_null.v1",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": observed_sha,
        "loading": "torch.load(weights_only=True, mmap=True); no organism restore or tensor mutation",
        "episode_count": len(episodes),
        "valid_episode_count": valid_count,
        "fresh_episodes": fresh_count,
        "old_episodes": old_count,
        "epoch_histogram": {str(epoch): epochs.count(epoch) for epoch in sorted(set(epochs))},
        "selected_pair_count": n_pairs,
        "selected_unique_pair_count": len(selected_pair_counts),
        "selected_repeated_pair_entries": n_pairs - len(selected_pair_counts),
        "selected_self_pair_count": sum(a == b for a, b in canonical_selected),
        "selected_repeated_pairs": [
            {"episode_a": a, "episode_b": b, "occurrences": count}
            for (a, b), count in sorted(selected_pair_counts.items()) if count > 1
        ],
        "selected_cross_epoch_pair_count": sum(epochs[a] != epochs[b] for a, b, _ in observed_pairs),
        "selected_different_concept_pair_count": sum(
            concepts[a] != concepts[b] for a, b, _ in observed_pairs),
        "selected_pairs": [{"episode_a": a, "episode_b": b, "abs_cosine": sim,
                            "concept_a": concepts[a], "concept_b": concepts[b],
                            "different_concept": concepts[a] != concepts[b]}
                           for a, b, sim in observed_pairs],
        "checkpoint_recomputed_similarity": observed,
        "selected_minus_all_unique_pairs_mean": (
            observed - all_pairs["all_pairs"]["mean"] if all_pairs.get("available") else None),
        "all_unique_real_pair_similarities": all_pairs,
        "prior_full_cycle_report_similarity": args.report_similarity,
        "report_similarity_delta": observed - args.report_similarity,
        "same_real_bank_random_pair_null": summarize(random_pair_scores),
        "same_real_bank_different_concept_pair_null": (
            summarize(different_concept_scores) if different_concept_scores else None),
        "same_real_bank_shuffled_order_null": summarize(permutation_scores),
        "selector_independent_response_predictability": response_metrics,
        "shuffled_order_lower_tail_empirical_p": p_lower,
        "shuffled_order_upper_tail_empirical_p": p_upper,
        "shuffled_order_two_sided_empirical_p": p_two_sided,
        "permutations": args.permutations,
        "random_pair_replicates": args.random_pair_replicates,
        "seed": args.seed,
        "caveat": "Shuffled-order null preserves the real EC vectors, errors, epochs, and their marginals, then permutes episode order and reruns the exact pair selector.",
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    payload = None
    output = args.report or (ROOT / "runs" / "swr_nrem_gate_probe"
                             / f"rem_real_episode_null_{time.time_ns()}.json")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"report_path={output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
