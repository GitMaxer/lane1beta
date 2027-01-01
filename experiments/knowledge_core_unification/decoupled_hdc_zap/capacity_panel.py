"""Independent matched-page experiment; exact HMT SDR math, not a Flat run.

All arms see the same routing observations and the same random facts. The
memory is a deliberately compressed superposition (not HypothesisBank), so
capacity/crosstalk are measured without storing a per-fact lookup table in
the read path. Read separate zone candidates, never a weighted memory sum.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from time import perf_counter
import numpy as np
from ziwago.core import harmonic_microzones as hmt
from .geometry import GeometryComposer, Layout, Knowledge
from .zap import ZoneActivationPattern, Chemistry, LearningEvidence

SEEDS = (16301, 16309, 16319, 16333, 16339, 16349, 16361, 16363)
LAYOUT = Layout((24, 24, 16))
WIDTHS = (256, 512)
LOADS = (8, 24, 64)
ZONES = 8
ARMS = ("A_hmt", "B_external", "C_fields", "H_hybrid")


def _rows(rng, n):
    return np.asarray([[np.sort(rng.choice(256, 5, replace=False)) for _ in range(8)]
                       for _ in range(n)], dtype=np.uint8)


def _noisy(rng, rows):
    out = rows.copy()
    for r in out:
        for m in rng.choice(8, 2, replace=False):
            v = r[m]
            new = int(rng.choice(np.setdiff1d(np.arange(256), v)))
            v[rng.integers(5)] = new
            v.sort()
    return out


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _features(seed, rows):
    """HMT source per role, stock-like HMT or signed role mixture, or fields."""
    sources = tuple(hmt.encode(v, dtype=np.float32) for v in rows)
    a = sum(hmt.rotate(v, np.full(8, shift)).reshape(-1, 64)
            for v, shift in zip(sources, (0, 37, 113)))
    rng = np.random.default_rng(seed + 50000)
    perms = tuple(rng.permutation(64) for _ in range(3))
    signs = tuple(rng.choice(np.array([-1, 1], np.int8), 64) for _ in range(3))
    b = sum(v.reshape(-1, 64)[:, p]*s for v, p, s in zip(sources, perms, signs))
    fields = tuple(LAYOUT.select_hmt(v, i) for i, v in enumerate(sources))
    return {"A_hmt": LAYOUT.split(a), "B_external": LAYOUT.split(b),
            "C_fields": fields, "H_hybrid": fields}, sum(p.nbytes+s.nbytes for p,s in zip(perms,signs))


def _observations(rng, n, prototypes):
    # A Markov chain: persistence is causal, not a hidden true-zone feature.
    z = int(rng.integers(ZONES)); zones = []; contexts = []
    for _ in range(n):
        if rng.random() < .35:
            z = int(rng.integers(ZONES))
        zones.append(z)
        contexts.append(prototypes[z] + rng.normal(0, .45, 16))
    return np.asarray(zones), np.asarray(contexts, dtype=np.float32)


def _gate(seed, rng, field_matrix, queries, true_zones):
    # Train once on route-only observations. No payload/target is provided.
    # The same sealed, held route receipts are used by every operator arm.
    prototypes = rng.normal(0, 1, (ZONES, 16)).astype(np.float32)
    fit_z, fit_c = _observations(rng, 384, prototypes)
    knowledge = tuple(Knowledge(LAYOUT, tuple(f[i] for f in field_matrix))
                      for i in range(len(field_matrix[0])))
    gate = ZoneActivationPattern(ZONES, 64, 16, max_active=2, seed=seed)
    state = gate.initial_state()
    chemistry = Chemistry(energy=1., adenosine=0., dopamine=.5, acetylcholine=.7)
    for i, (zone, context) in enumerate(zip(fit_z, fit_c)):
        h = knowledge[int(rng.integers(len(knowledge)))]
        receipt, state = gate.step(h, context, chemistry, state)
        admitted = gate.learn(receipt, int(zone), LearningEvidence(event_id=receipt.event_id, confidence=1, observed=True, local=True))
        if not admitted:
            raise RuntimeError(f"route calibration refused: {admitted.status}")
    state = gate.initial_state()
    selected, weights = [], []
    contexts = prototypes[true_zones] + rng.normal(0, .45, (len(true_zones), 16))
    for query, context in zip(queries, contexts):
        receipt, state = gate.step(knowledge[int(query)], context, chemistry, state, remember=False)
        zs = tuple(int(x) for x in receipt.active_zones)
        w = np.asarray(receipt.weights, dtype=np.float32)
        ws = tuple(float(w[z]) for z in zs) if w.shape == (ZONES,) else tuple(float(t) for t in w)
        order = sorted(range(len(zs)), key=lambda i:(-ws[i], zs[i]))
        selected.append(tuple(zs[i] for i in order)); weights.append(tuple(ws[i] for i in order))
    return selected, weights, gate


def _decode(pages, keys, dictionary, routes, weights):
    """Separate hypothesis scores per zone, then rank at decision boundary."""
    predicted = np.full(len(keys), -1, dtype=int)
    selected_z = np.full(len(keys), -1, dtype=int)
    for i, (key, zones, w) in enumerate(zip(keys, routes, weights)):
        best = -np.inf
        for z, weight in zip(zones, w):
            profile = dictionary @ (pages[z] * key)
            scale = np.linalg.norm(pages[z] * key)*np.sqrt(pages.shape[1])
            if scale <= 0:
                continue
            profile = profile / scale
            idx = int(np.argmax(profile))
            score = float(profile[idx])*float(weight)
            if score > best:
                best, predicted[i], selected_z[i] = score, idx, z
    return predicted, selected_z


def _count(pred, correct):
    return int(np.count_nonzero(pred == correct))


def run_owner(seed):
    rng = np.random.default_rng(seed)
    # Same 64 queries in every zone, conflicting payload assignments by zone.
    # This is intentional contextual interference, not a model of prose.
    rows = tuple(_rows(rng, 64) for _ in range(3))
    noisy = tuple(_noisy(rng, r) for r in rows)
    fields, b_constants = _features(seed, rows)
    corrupted, _ = _features(seed, noisy)
    payload = np.stack([rng.permutation(64) for _ in range(ZONES)])
    route_queries = np.tile(np.arange(64), ZONES)
    route_zones = np.repeat(np.arange(ZONES), 64)
    order = rng.permutation(len(route_queries))
    # Ground-truth ordering hidden from learned gate via random permutation.
    sels, ws, gate = _gate(seed, rng, fields["C_fields"], route_queries[order], route_zones[order])
    inverse = np.argsort(order)
    sels = [sels[i] for i in inverse]; ws = [ws[i] for i in inverse]
    result = {"seed": seed, "routing": {"queries": len(route_zones),
              "top1": sum(int(bool(s) and s[0] == z) for s,z in zip(sels,route_zones)),
              "selected_coverage": sum(int(z in s) for s,z in zip(sels,route_zones)),
              "selected_reads": sum(map(len,sels)), "route_updates": gate.parameter_version,
              "router_parameter_bytes": gate.parameter_bytes,
              "router_recurrent_bytes": gate.initial_state().nbytes, "router_pending_bytes": gate.pending_bytes, "router_receipt_bytes": gate.receipt_bytes}, "rows": []}
    for width in WIDTHS:
        dictionary = rng.choice(np.array([-1., 1.], np.float32), (64, width))
        for arm in ARMS:
            composer = GeometryComposer(LAYOUT, width, width//2 if arm == "H_hybrid" else width, seed+width)
            t = perf_counter(); ck = composer.compose_many(fields[arm]); nk = composer.compose_many(corrupted[arm]); elapsed = perf_counter()-t
            keys, damaged = ck.vector, nk.vector
            assert keys.shape == damaged.shape == (64, width) and keys.dtype == np.float32
            for load in LOADS:
                pages = np.stack([np.sum(keys[:load]*dictionary[p[:load]], axis=0, dtype=np.float32)
                                  for p in payload])
                index = np.flatnonzero(route_queries < load)
                q, z = route_queries[index], route_zones[index]
                y = payload[z,q]
                same = [sels[i] for i in index]; weight = [ws[i] for i in index]
                top1 = [s[:1] for s in same]; one = [(1.,)*len(s) for s in top1]
                oracle = [(int(v),) for v in z]; unit = [(1.,)]*len(z)
                # Wrong route control same number of reads as learned top-k.
                permuted = [tuple((a+1)%ZONES for a in s) for s in same]
                t = perf_counter()
                p0, _ = _decode(pages, keys[q], dictionary, top1, one)
                pn, _ = _decode(pages, damaged[q], dictionary, top1, one)
                p2, _ = _decode(pages, keys[q], dictionary, same, weight)
                p2n, _ = _decode(pages, damaged[q], dictionary, same, weight)
                po, _ = _decode(pages, keys[q], dictionary, oracle, unit)
                pp, _ = _decode(pages, keys[q], dictionary, permuted, weight)
                decode_seconds = perf_counter()-t
                # Controlled local edit: old binding known in this test only.
                # Measure all other learned bindings, not just mean cosine.
                before = _digest(pages[1:]); old = int(payload[0,0]); new = (old+1)%64
                changed = pages.copy(); changed[0] += keys[0]*(dictionary[new]-dictionary[old])
                edited, _ = _decode(changed, keys[q], dictionary, top1, one)
                assert _digest(changed[1:]) == before
                mask = (z!=0)|(q!=0); old_correct = mask & (p0 == y)
                result["rows"].append(dict(width=width,load=load,arm=arm,n=len(y),
                    clean_top1=_count(p0,y),noise_top1=_count(pn,y),clean_topk=_count(p2,y),noise_topk=_count(p2n,y),
                    clean_oracle=_count(po,y),clean_permuted=_count(pp,y),nonedited_before=int(old_correct.sum()),
                    nonedited_preserved=int(np.sum(old_correct & (edited==y))),edit_correct=int(edited[0]==new),
                    untouched_other_zone_bytes=True,page_bytes=pages.nbytes,dictionary_bytes=dictionary.nbytes,
                    map_bytes=composer.parameter_nbytes+(b_constants if arm=="B_external" else 0),
                    h_bytes_per_query=64*4,compose_seconds_128=elapsed,decode_seconds_6_reads=decode_seconds,
                    key_sha256=_digest(keys)))
    return result


def summarize(groups):
    sums = ("n","clean_top1","noise_top1","clean_topk","noise_topk","clean_oracle","clean_permuted",
            "nonedited_before","nonedited_preserved","edit_correct")
    rows=[]
    for width in WIDTHS:
        for load in LOADS:
            for arm in ARMS:
                entries=[x for g in groups for x in g["rows"] if (x["width"],x["load"],x["arm"])==(width,load,arm)]
                row={k:entries[0][k] for k in ("width","load","arm","page_bytes","dictionary_bytes","map_bytes","h_bytes_per_query")}
                row.update({k:sum(r[k] for r in entries) for k in sums}); row["owners"]=len(entries); rows.append(row)
    return {"origin":"synthetic canonical SDR / exact HMT math, not actual Flat", "production_enabled":False,
            "scope":"same facts and shared trained router across arms; compressed associative pages; known-value edit; no unknown fact inference",
            "routing":{k:sum(g["routing"][k] for g in groups) for k in ("queries","top1","selected_coverage","selected_reads","route_updates")},
            "router_bytes_per_owner":{k:groups[0]["routing"][k] for k in ("router_parameter_bytes","router_recurrent_bytes","router_pending_bytes","router_receipt_bytes")},
            "seeds":[g["seed"] for g in groups],"aggregate":rows,"owners":groups}


def main():
    p=argparse.ArgumentParser(); p.add_argument("--smoke",action="store_true"); args=p.parse_args()
    print(json.dumps(summarize([run_owner(seed) for seed in (SEEDS[:1] if args.smoke else SEEDS)]),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
