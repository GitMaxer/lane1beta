"""Offline same-organism DHT address geometry probe. Never called by living memory.

This evaluates *exact address ties*, not native multiprobe recall or semantic
correctness. A deterministic dense Gaussian sidecar can distinguish some
legacy sampling-nullspace perturbations without changing any native address,
role code, episode ID, checkpoint, global RNG or learning mechanism. A reduced
projection has its own nullspace and cannot guarantee collision-free recall.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
import struct
from typing import Sequence

import torch


@torch.no_grad()
def probe_residual_addresses(dht, references: torch.Tensor, queries: torch.Tensor,
                             expected_reference_indices: Sequence[int], *,
                             source_sha256: str, shard_idx: int,
                             projection_dim: int = 32) -> dict:
    """Compare full geometry and a seeded sidecar *within* native exact-code ties.

    ``source_sha256`` identifies the exact captured source by caller attestation;
    it is not proof of an organism state by itself. ``expected_reference_indices``
    is external ground truth, not a label inferred from the address or model.
    Rows are physically measured vectors (flattening/batch semantics are the
    caller's responsibility); this function does not capture or mutate them.
    """
    if (not isinstance(source_sha256, str) or len(source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in source_sha256)):
        raise ValueError("An exact source SHA-256 identity is required")
    if type(shard_idx) is not int or not 0 <= shard_idx < dht.n_shards:
        raise ValueError("Invalid native shard index")
    if type(projection_dim) is not int or projection_dim < 1:
        raise ValueError("projection_dim must be a positive integer")
    if any(not isinstance(x, torch.Tensor) or x.layout != torch.strided
           or not x.is_floating_point() or x.ndim != 2 or x.numel() == 0
           for x in (references, queries)) or references.shape[1] != queries.shape[1]:
        raise ValueError("Expected nonempty [sample, coordinate] floating tensors of equal width")
    refs, qs = (x.detach().to(device="cpu", dtype=torch.float64) for x in (references, queries))
    if not bool(torch.isfinite(refs).all()) or not bool(torch.isfinite(qs).all()):
        raise ValueError("Address geometry inputs must be finite")
    expected = list(expected_reference_indices)
    if (len(expected) != len(qs)
            or any(type(i) is not int or not 0 <= i < len(refs) for i in expected)):
        raise ValueError("Expected one valid reference index per query")
    width = refs.shape[1]
    namespace = f"lane1-residual-gaussian-v1:{source_sha256}:{shard_idx}:{width}:{projection_dim}"
    seed = int.from_bytes(hashlib.sha256(namespace.encode()).digest()[:8], "little") & ((1 << 63)-1)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    basis = torch.randn(projection_dim, width, generator=rng, dtype=torch.float64) / math.sqrt(projection_dim)
    basis_sha = hashlib.sha256(struct.pack(f"<{basis.numel()}d", *basis.flatten().tolist())).hexdigest()
    sampled = sorted({(17*b + shard_idx*13) % width for b in range(dht.n_blocks)})
    ref_codes = [dht.vector_to_block_code(row, shard_idx=shard_idx) for row in refs]
    groups = {}
    for i, code in enumerate(ref_codes):
        groups.setdefault(code, []).append(i)
    counts = Counter(len(rows) for rows in groups.values())
    results = []
    for q, target in zip(qs, expected):
        code = dht.vector_to_block_code(q, shard_idx=shard_idx)
        candidates = groups.get(code, [])
        full_rank = projected_rank = None
        projected_distance_ties = None
        if target in candidates:
            delta = refs[candidates] - q
            full = delta.square().sum(dim=-1).tolist()
            projected = (delta @ basis.t()).square().sum(dim=-1).tolist()
            if not all(math.isfinite(v) for v in full + projected):
                raise ValueError("Nonfinite address distance")
            full_rank = sorted(zip(full, candidates)).index((full[candidates.index(target)], target)) + 1
            projected_rank = sorted(zip(projected, candidates)).index((projected[candidates.index(target)], target)) + 1
            projected_distance_ties = projected.count(projected[candidates.index(target)])
        results.append({"expected_reference_index": target,
                        "exact_address_candidates": len(candidates),
                        "target_in_exact_address": target in candidates,
                        "full_geometry_rank_within_address": full_rank,
                        "projected_rank_within_address": projected_rank,
                        "projected_target_distance_ties": projected_distance_ties})
    return {"protocol": "offline_exact_address_collision_probe_v1",
            "source_sha256": source_sha256, "basis_sha256_fp64le": basis_sha,
            "projection_seed": seed, "width": width, "projection_dim": projection_dim,
            "native_sampled_coordinates": sampled,
            "native_omitted_coordinates": width-len(sampled),
            "reference_count": len(refs), "distinct_native_addresses": len(groups),
            "address_group_size_histogram": dict(sorted(counts.items())),
            "same_address_reference_pairs": sum(len(v)*(len(v)-1)//2 for v in groups.values()),
            "rows": results,
            "claim": "exact-address geometry only; no native recall, training or semantic evidence"}


def _chronology_conflict_fields(conflicts):
    """Add explicit conflict counts only when the resident evidence conflicts."""
    if not conflicts:
        return {}
    return {"contradictory_trajectory_count": len(conflicts),
            "chronology_conflict_classes": dict(sorted(Counter(
                reason for reasons in conflicts.values() for reason in reasons).items()))}


def audit_dht_transition_provenance(hippocampus) -> dict:
    """Classify stored graph edges against caller-attested observations, read-only.

    This is not a causal-inference algorithm. Even an edge that coincides with
    observed contiguous steps could have been created by proximity/concept
    similarity. An unlinked episode or missing receipt is explicitly unknown.
    """
    from .hippocampus import _episode_chronology, _chronology_key, _chronology_conflicts, _provenance_adjacent
    dht = getattr(hippocampus, "vsa_dht", None)
    if dht is None:
        return {"status": "unavailable", "reason": "missing_vsa_dht"}
    episodes = list(hippocampus.episodes)
    records = [_episode_chronology(ep) for ep in episodes]
    counts = Counter(_chronology_key(record) for record in records if record is not None)
    conflicts = _chronology_conflicts(records)
    owners = {}
    unlinked = stale = 0
    for ep, record in zip(episodes, records):
        payload = ep[5] if len(ep) > 5 and isinstance(ep[5], dict) else {}
        eid = payload.get("dht_episode_id")
        if type(eid) is not int:
            unlinked += 1
        elif eid not in dht.episodes_vsa:
            stale += 1
        else:
            owners.setdefault(eid, []).append(record)
    classes = Counter({key: 0 for key in (
        "ghost_endpoint", "unresolved_owner", "missing_or_ambiguous_provenance",
        "consistent_forward_observation", "consistent_reverse_observation",
        "same_trajectory_nonadjacent", "different_source_or_trajectory")})
    for u, neighbors in dht.ppr_adj.items():
        for v in neighbors:
            if u not in dht.episodes_vsa or v not in dht.episodes_vsa:
                classes["ghost_endpoint"] += 1
                continue
            a, b = owners.get(u, []), owners.get(v, [])
            if len(a) != 1 or len(b) != 1:
                classes["unresolved_owner"] += 1
                continue
            a, b = a[0], b[0]
            if (a is None or b is None or counts[_chronology_key(a)] != 1
                    or counts[_chronology_key(b)] != 1
                    or _chronology_key(a)[:2] in conflicts
                    or _chronology_key(b)[:2] in conflicts):
                classes["missing_or_ambiguous_provenance"] += 1
            elif _provenance_adjacent(a, b, 1, counts, conflicts):
                classes["consistent_forward_observation"] += 1
            elif _provenance_adjacent(a, b, -1, counts, conflicts):
                classes["consistent_reverse_observation"] += 1
            elif _chronology_key(a)[:2] == _chronology_key(b)[:2]:
                classes["same_trajectory_nonadjacent"] += 1
            else:
                classes["different_source_or_trajectory"] += 1
    return {"status": "observed_metadata_only", "episode_rows": len(episodes),
            "unlinked_episode_rows": unlinked, "stale_link_rows": stale,
            "contested_owner_ids": sum(len(v) != 1 for v in owners.values()),
            "directed_graph_edges": sum(classes.values()), "link_classes": dict(classes),
            **_chronology_conflict_fields(conflicts),
            "claim": "edge consistency with attested chronology, not causal origin or replay benefit"}


def audit_swr_provenance_expectation(hippocampus, direction: str = "auto") -> dict:
    """Exact conditional expectation for the current SWR sampler's provenance yield.

    This integrates over every seed index with its actual multinomial weight
    using the same `_swr_window` helper as native replay. It makes no RNG draw,
    modifies no episode/epoch and never performs a synaptic update. The result
    concerns eligibility under caller-attested chronology, not utility or
    language retention. Noncontiguous but proven pairs outside a selected
    native window are intentionally not promoted to live plasticity.
    """
    from .hippocampus import _episode_chronology, _chronology_key, _chronology_conflicts, _provenance_adjacent, _swr_window
    if direction not in ("auto", "forward", "reverse"):
        raise ValueError("Invalid SWR replay direction")
    n = len(hippocampus.episodes)
    if n == 0:
        return {"status": "no_episodes", "expected_eligible": 0., "expected_proven": 0.,
                "expected_blocked": 0., "probability_any_proven": 0., "windows": []}
    _, errs, _, _, probs, k = hippocampus._prepare_swr_replay(learn=True)
    records = [_episode_chronology(ep) for ep in hippocampus.episodes]
    counts = Counter(_chronology_key(c) for c in records if c is not None)
    conflicts = _chronology_conflicts(records)
    unique = {_chronology_key(c): c for c in records if c is not None and counts[_chronology_key(c)] == 1}
    bank_proven = sum(_provenance_adjacent(c, unique.get((*key[:2], key[2]+1)), 1, counts, conflicts)
                      for key, c in unique.items())
    weights = probs.tolist(); total = math.fsum(weights)
    grouped = {}
    for seed, weight in enumerate(weights):
        step_dir, ids = _swr_window(seed, k, n, direction, errs)
        n_proven = sum(_provenance_adjacent(records[a], records[b], step_dir, counts, conflicts)
                       for a, b in zip(ids, ids[1:]))
        key = (step_dir, tuple(ids))
        group = grouped.setdefault(key, {"mass": [], "proven": n_proven})
        group["mass"].append(weight / total)
    rows = [{"direction": "forward" if k[0] == 1 else "reverse", "episode_indices": list(k[1]),
             "probability": math.fsum(v["mass"]), "eligible": max(0,len(k[1])-1),
             "proven": v["proven"]} for k,v in sorted(grouped.items())]
    eligible = math.fsum(row["probability"]*row["eligible"] for row in rows)
    proven = math.fsum(row["probability"]*row["proven"] for row in rows)
    return {"status": "conditional_sampler_expectation", "episode_rows": n,
            "observed_adjacent_pairs_in_bank": bank_proven,
            "expected_eligible": eligible, "expected_proven": proven,
            "expected_blocked": max(0., eligible-proven),
            "probability_any_proven": math.fsum(r["probability"] for r in rows if r["proven"] > 0),
            "windows": rows,
            **_chronology_conflict_fields(conflicts),
            "claim": "exact selection-weight expectation; chronology attestation only, no causal or learning-benefit claim"}


def audit_chronological_replay_candidate(hippocampus, direction: str = "auto", *,
                                         event_cost: float = 1.0, transition_cost: float = 1.0) -> dict:
    """Offline strict chronological-window alternative; never executes replay.

    Preserve the actual priority mass on each seed. Build unique attested
    predecessor/successor chains, using the existing strict adjacency predicate.
    Clamp each window within the seed's own chain instead of storage order;
    unknown/ambiguous singleton seeds keep their mass but yield no transition.
    Auto direction uses chain position and effective window length instead of
    storage index. This is a new candidate *hypothesis*, not native policy.
    Costs are caller-supplied abstract units, not measured GPU/physical ticks.
    """
    from .hippocampus import _episode_chronology, _chronology_key, _chronology_conflicts, _provenance_adjacent, _swr_window
    if direction not in ("auto", "forward", "reverse"):
        raise ValueError("Invalid SWR replay direction")
    if any(not isinstance(x, (int,float)) or not math.isfinite(float(x)) or x < 0
           for x in (event_cost, transition_cost)):
        raise ValueError("Replay work costs must be finite and nonnegative")
    n = len(hippocampus.episodes)
    if not n:
        return {"status": "no_episodes", "native": None, "candidate": None, "windows": []}
    _, errs, _, _, probs, k = hippocampus._prepare_swr_replay(learn=True)
    records = [_episode_chronology(ep) for ep in hippocampus.episodes]
    counts = Counter(_chronology_key(c) for c in records if c is not None)
    conflicts = _chronology_conflicts(records)
    unique = {_chronology_key(c): idx for idx,c in enumerate(records)
              if c is not None and counts[_chronology_key(c)] == 1}
    next_idx, prev_idx = {}, {}
    for key, i in unique.items():
        j = unique.get((*key[:2], key[2]+1))
        if j is not None and _provenance_adjacent(records[i], records[j], 1, counts, conflicts):
            next_idx[i], prev_idx[j] = j, i
    component = {}
    for i in range(n):
        if i in prev_idx:
            continue
        chain = [i]
        while chain[-1] in next_idx:
            chain.append(next_idx[chain[-1]])
        immutable = tuple(chain)
        component.update({idx:(immutable,pos) for pos,idx in enumerate(immutable)})
    assert len(component) == n  # attested steps strictly increase; no cycle
    weights = probs.tolist(); total = math.fsum(weights)
    mean_error = float(errs.mean()) if direction == "auto" else 0.
    native_rows, candidate_rows = [], []
    results = []
    for seed, weight in enumerate(weights):
        mass = weight / total
        native_dir, native_ids = _swr_window(seed,k,n,direction,errs)
        native_good = sum(_provenance_adjacent(records[a], records[b], native_dir, counts, conflicts)
                          for a,b in zip(native_ids,native_ids[1:]))
        chain,pos = component[seed]
        # Auto uses original bank mean, preserving the original error
        # threshold while replacing only the storage-position eligibility.
        kk = min(k,len(chain))
        candidate_direction = direction
        if direction == "auto":
            candidate_direction = ("reverse" if pos >= kk-1 and
                                   float(errs[seed]) > 1.25*mean_error else "forward")
        step_dir, positions = _swr_window(pos,kk,len(chain),candidate_direction,errs)
        guided_ids = [chain[p] for p in positions]
        guided_good = sum(_provenance_adjacent(records[a], records[b], step_dir, counts, conflicts)
                          for a,b in zip(guided_ids,guided_ids[1:]))
        assert guided_good == max(0,len(guided_ids)-1)
        native_rows.append((mass,len(native_ids),native_good))
        candidate_rows.append((mass,len(guided_ids),guided_good))
        results.append({"seed_episode_index": seed, "probability": mass,
                        "seed_chronology": records[seed],
                        "native_episode_indices": native_ids, "native_proven": native_good,
                        "candidate_episode_indices": guided_ids,
                        "candidate_chronologies": [records[i] for i in guided_ids],
                        "candidate_direction": "forward" if step_dir == 1 else "reverse",
                        "candidate_proven": guided_good})
    def summary(rows):
        events = math.fsum(w*n for w,n,g in rows)
        proven = math.fsum(w*g for w,n,g in rows)
        eligible = math.fsum(w*max(0,n-1) for w,n,g in rows)
        cost = float(event_cost)*events + float(transition_cost)*proven
        return {"expected_events": events, "expected_proven": proven,
                "expected_blocked": max(0.,eligible-proven),
                "probability_any_proven": math.fsum(w for w,n,g in rows if g > 0),
                "proven_per_event": proven/events if events > 0 else None,
                "expected_abstract_cost": cost,
                "abstract_cost_per_proven": cost/proven if proven > 0 else None}
    return {"status": "offline_chronological_candidate", "episode_rows": n,
            "attested_bank_pairs": len(next_idx), "direction": direction,
            "cost_units": {"event": float(event_cost), "proven_transition": float(transition_cost)},
            "native": summary(native_rows), "candidate": summary(candidate_rows), "windows": results,
            "comparison_scope": "strict provenance gate, not the default legacy transition policy",
            **_chronology_conflict_fields(conflicts),
            "claim": "same seed-priority mass and attested chronology only; no native scheduler or learning execution"}


def audit_dht_ppr_truncation(dht, seed_episode_ids, *, damping: float = 0.85,
                             max_iters: int = 15, top_k: int = 5,
                             cutoff: float = 1e-6) -> dict:
    """Compare finite-step directed graph transport with/without frontier pruning.

    Explicit live episode seeds only (no concept or LSH seed inference).
    The analytical bound is in exact arithmetic for substochastic transport;
    implementation uses ordinary Python floating point and reports its observed
    residual separately. No native recall or learning policy is modified.
    """
    if (type(max_iters) is not int or max_iters < 1
            or type(top_k) is not int or top_k < 1
            or not math.isfinite(float(damping)) or not 0.05 <= damping <= 0.95
            or not math.isfinite(float(cutoff)) or cutoff < 0):
        raise ValueError("Invalid PPR diagnostic controls")
    ids = list(seed_episode_ids)
    live = dht.episodes_vsa
    if not ids or any(type(i) is not int or i not in live for i in ids):
        raise ValueError("Expected explicit live episode seeds")
    counts = Counter(ids)
    p0 = {i: counts[i] / len(ids) for i in sorted(counts)}
    edges = {}
    for u in sorted(live):
        row = sorted((v,w) for v,w in dht.ppr_adj.get(u, {}).items() if v in live)
        if any(not math.isfinite(w) or w <= 0 for _,w in row):
            raise ValueError("Nonpositive or nonfinite graph weights")
        if not row:
            edges[u] = ((u,1.0),)
        else:
            row,total=dht._ppr_weight_normalization(row)
            edges[u]=tuple((v,w/max(1e-6,total)) for v,w in row)

    def advance(p, threshold):
        next_p={i:(1-damping)*x for i,x in p0.items()}
        dropped=[]; visits=0
        for u,x in sorted(p.items()):
            if x < threshold:
                dropped.append(x)
                continue
            for v,w in edges[u]:
                next_p[v]=next_p.get(v,0.0)+damping*x*w
                visits+=1
        return next_p,math.fsum(dropped),visits

    full=pruned=dict(p0)
    bound=0.0; rows=[]; full_visits=pruned_visits=0
    for step in range(1,max_iters+1):
        full,_,fv=advance(full,0.)
        pruned,dropped,pv=advance(pruned,cutoff)
        full_visits+=fv;pruned_visits+=pv
        bound=damping*(bound+dropped)
        actual=math.fsum(abs(full.get(i,0.)-pruned.get(i,0.)) for i in full.keys()|pruned.keys())
        rows.append({"step":step,"dropped_mass":dropped,"analytical_l1_bound":bound,
                     "observed_l1_difference":actual})
    full_rank=sorted(live,key=lambda i:(-full.get(i,0.),i))
    pruned_rank=sorted(live,key=lambda i:(-pruned.get(i,0.),i))
    cut=min(top_k,len(live))
    top=pruned_rank[:cut]
    gap=(pruned.get(top[-1],0.)-pruned.get(pruned_rank[cut],0.)
         if cut<len(live) else None)
    # Strict positive observed margin above the exact-arithmetic bound
    # is only a sufficient, not necessary, condition. Keep a conservative
    # floating tolerance; this is not an interval-arithmetic certificate.
    separated=(gap is None or gap>bound+1e-12)
    return {"protocol":"offline_finite_step_ppr_pruning_audit_v1",
            "live_episodes":len(live),"damping":damping,"iterations":max_iters,
            "cutoff":cutoff,"steps":rows,"full_edge_visits":full_visits,
            "pruned_edge_visits":pruned_visits,
            "full_top_ids":full_rank[:cut],"pruned_top_ids":top,
            "pruned_score_gap":gap,"analytical_l1_bound":bound,
            "top_membership_margin_condition":separated,
            "claim":"analytical finite-step bound, floating numerical comparison; no stationary, native training or semantic recall guarantee"}
