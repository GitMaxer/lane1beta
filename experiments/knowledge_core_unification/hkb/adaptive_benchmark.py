"""HKB-05 reproducible CPU control. No native read or learned query labels."""

from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .adaptive import AdaptiveIndex, _split
from .body import KnowledgeBody
from .bound_world import FACETS, HOME, ROLES, report
from .content_benchmark import elapsed
from .content_bound import bounded_search
from .content_scalar import SearchGeometry
from .content_search import distance, search
from .contract import LABELS, decode, encode
from .lattice import Field
from .sealed_read import SealedMemory
from .superposition import Memory

SEEDS = (9803, 9811, 9829)
PANELS = ("common", "sparse", "levels")
ARGS = (HOME, "sense", *ROLES)


def draw(rng, panel):
    facets = (
        sorted(map(int, rng.choice(FACETS, 4, replace=False)))
        if panel == "sparse"
        else FACETS[:4]
    )
    rows = []
    for i in facets:
        # Fixed ordinals, both varying, or fixed triangle respectively.
        level = i if panel == "common" else int(rng.integers(64))
        p = (
            (0.2, 0.3, 0.5)
            if panel == "levels"
            else tuple(map(float, rng.dirichlet(np.ones(3))))
        )
        rows.append((i, level, p))
    return Field(tuple(rows))


def observe(b, who, field, revision=0):
    state = {i: p for i, _, p in field.rows}
    for group in ("red", "blue"):
        packet = decode(report("obs-" + who, group, who, state, revision))
        packet["after_levels"] = {LABELS[i]: level for i, level, _ in field.rows}
        b.write(encode(packet), expected_prior=revision - 1 if revision else None)


def population(seed, panel, n):
    rng = np.random.default_rng(seed)
    ids = [f"entry-{j}" for j in rng.permutation(n)]
    b = KnowledgeBody("pruning", [*ids, "sensor"], {"sense": ROLES})
    fields = [draw(rng, panel) for _ in ids]
    for who, f in zip(ids, fields, strict=True):
        observe(b, who, f)
    probes = []
    for j in (0, n // 2, n - 1):
        field = fields[j]
        noisy = Field(
            tuple(
                (i, min(63, l + 1), tuple(0.91 * v + 0.03 for v in p))
                for i, l, p in field.rows
            )
        )
        probes.extend(
            [
                ("repeat", field, 1),
                ("noisy", noisy, 4),
                ("partial", Field(field.rows[:2]), 4),
            ]
        )
    held = np.random.default_rng(seed + 30000)
    probes.extend(("held", draw(held, panel), k) for k in (1, 4, 4))
    return b, probes, ids[0]


def run(seed, panel, width, n=192):
    b, probes, who = population(seed, panel, n)
    m = Memory.acquire(b, ("sense",), width=width, seed=seed)
    seal, seal_ms = elapsed(lambda: SealedMemory(m))
    geometry, scalar_ms = elapsed(lambda: SearchGeometry(seal))
    fixed, fixed_ms = elapsed(lambda: AdaptiveIndex(seal, False))
    adaptive, fit_ms = elapsed(lambda: AdaptiveIndex(seal))

    # Strong warm flat control: exact same recovered values and directory,
    # no per-query integrity check. Compare ranking, not its authority.
    def flatten():
        return {key: v for page in m.pages for key, v in page.unbind(seed).items()}

    flat, flat_build_ms = elapsed(flatten)

    rows = []
    for j, (kind, cue, k) in enumerate(probes):

        def scan(cue=cue, k=k):
            hits = []
            for key, value in flat.items():
                score, cov, _ = distance(cue, value)
                if score is not None and cov >= 0.5:
                    hits.append((score, -cov, key))
            return sorted(hits)[:k]

        def bounded(cue=cue, k=k, **mode):
            return bounded_search(seal, *ARGS, cue, top_k=k, **mode).result

        methods = {
            "full": lambda cue=cue, k=k: search(m, *ARGS, cue, top_k=k),
            "coverage": bounded,
            "scalar": lambda: bounded(geometry=geometry),
            "fixed": lambda: bounded(index=fixed),
            "adaptive": lambda: bounded(index=adaptive),
            "flat": scan,
        }
        names = list(methods)
        times = {}
        results = {}
        for name in names[j % 6 :] + names[: j % 6]:
            results[name], ms = elapsed(methods[name])
            times[name] = round(ms, 4)
        oracle = results["full"]
        flat_hits = results.pop("flat")
        assert [(h.distance, -h.coverage, h.address) for h in oracle.hits] == flat_hits
        for r in results.values():
            assert replace(r, decoded_pages=oracle.decoded_pages) == oracle
        rows.append(
            {
                "kind": kind,
                "top_k": k,
                "status": oracle.status,
                "exact": True,
                "ms": times,
                "pages": {name: r.decoded_pages for name, r in results.items()},
            }
        )

    # Change values in place. Time only the marginal index layer on the
    # already refreshed seal. Compare with full relearning of that same M.
    before = flat[(*HOME, "sense", "agent", who, "patient")]
    corrected = Field(tuple((i, 63 - l, tuple(reversed(p))) for i, l, p in before.rows))
    observe(b, who, corrected, 1)
    updated = seal.reseal(m.refresh())
    incremental, edit_ms = elapsed(lambda: adaptive.reseal_copy(updated))
    cold, cold_ms = elapsed(lambda: AdaptiveIndex(updated))
    oracle = search(updated.memory, *ARGS, corrected)
    for idx in (incremental, cold):
        r = bounded_search(updated, *ARGS, corrected, index=idx).result
        assert replace(r, decoded_pages=oracle.decoded_pages) == oracle
    assert oracle.hits[0].address[5] == who
    cells = sum(map(len, adaptive.blocks))
    assert cells == sum(len(v.rows) for v in flat.values()) == 4 * n
    layout = {
        LABELS[i]: _split(adaptive.layout[i])
        for i in FACETS
        if any(v.mask & (1 << i) for v in flat.values())
    }
    return {
        "seed": seed,
        "panel": panel,
        "width": width,
        "n": n,
        "layout": layout,
        "allocation": m.allocation(),
        "bytes_extra": {
            "cells": cells,
            "layout": len(adaptive.layout),
            "digest": len(adaptive._pin),
            "flat_f64_triples_and_level": 32 * cells,
        },
        "build_ms": {
            "seal": seal_ms,
            "scalar": scalar_ms,
            "fixed": fixed_ms,
            "adaptive": fit_ms,
            "flat": flat_build_ms,
        },
        "correction": {
            "reused": incremental.reused_pages,
            "refit": incremental.refitted,
            "incremental_ms": edit_ms,
            "cold_ms": cold_ms,
            "exact": True,
        },
        "rows": rows,
    }


def summary(cases):
    rows = [r for case in cases for r in case["rows"]]
    return {
        "queries": len(rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "pages": {
            name: sum(r["pages"][name] for r in rows) for name in rows[0]["pages"]
        },
        "ms_p50_p95": {
            name: np.round(
                np.percentile([r["ms"][name] for r in rows], [50, 95]), 3
            ).tolist()
            for name in rows[0]["ms"]
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    for seed in SEEDS:
        for panel in PANELS:
            for width in (256, 512):
                case = run(seed, panel, width)
                cases.append(case)
                print(seed, panel, width, summary([case])["pages"], flush=True)
    totals = {p: summary([c for c in cases if c["panel"] == p]) for p in PANELS}
    totals["all"] = summary(cases)
    report = {
        "cases": cases,
        "summary": totals,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "native_activation": False,
    }
    args.out.write_text(
        json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
