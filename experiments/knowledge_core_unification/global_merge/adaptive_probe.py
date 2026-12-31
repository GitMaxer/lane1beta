"""One more measured facet, only when content retrieval was ambiguous."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from ..hkb.adaptive_benchmark import ARGS
from ..hkb.bound_world import FACETS
from ..hkb.lattice import Field
from .adaptive_joint import cohort, transduce

EXTRA = FACETS[4:]
AVAILABLE = sum(1 << i for i in FACETS)


def probe(core, seed, point, substitute):
    def read(field, first=False):
        start = perf_counter()
        if first:
            frame, hint = core.search_with_hint(
                *ARGS, field, point, AVAILABLE, seed=seed
            )
        else:
            hint = None
            frame = core.search(
                *ARGS,
                field,
                point,
                seed=seed,
                sealed=True,
                adaptive_bound=True,
                top_k=4,
            )
        elapsed = round(1000 * (perf_counter() - start), 4)
        assert not frame.execution_permitted
        # Identical k, thresholds, cue, generation and chart for all arms.
        full = core.search(*ARGS, field, point, seed=seed, top_k=4)
        hit = frame.search
        if hit is not None:
            hit = replace(hit, decoded_pages=full.search.decoded_pages)
        assert replace(frame, search=hit) == full
        return frame, hint, elapsed

    cue = transduce(point)
    initial, hint, ms = read(cue, True)
    result = {"initial": (initial, ms)}
    for arm, i in (("chosen", hint), ("first", EXTRA[0]), ("substitute", hint)):
        if initial.status == "ambiguous" and i is not None:
            extra = transduce(substitute if arm == "substitute" else point, (i,))
            followup, _, cost = read(Field(cue.rows + extra.rows))
            assert followup.generation == initial.generation
            result[arm] = followup, cost
        else:
            result[arm] = initial, 0.0
    full, _, cost = read(transduce(point, FACETS))
    result["eight"] = full, cost
    return hint, result


def run(seed):
    core, _, probes = cohort(seed, list(FACETS))
    snapshot = core.snapshot()
    # Charge the first read separately. No query or result cache.
    point = probes[0][1]
    start = perf_counter()
    core.search(
        *ARGS, transduce(point), point, seed=seed, sealed=True, adaptive_bound=True
    )
    cold = round(1000 * (perf_counter() - start), 4)
    rows = []
    for j, (who, point) in enumerate(probes):
        # The next independent scene supplies the mismatched control.
        hint, arms = probe(core, seed, point, probes[(j + 1) % len(probes)][1])
        outcomes = {}
        for arm, (frame, cost) in arms.items():
            status = frame.status
            if status == "candidate_only":
                status = "correct" if frame.search.candidate[5] == who else "wrong"
            page_count = (
                frame.search.decoded_pages
                if frame.search is not None and cost > 0
                else 0
            )
            outcomes[arm] = {"status": status, "pages": page_count, "ms": cost}
        rows.append({"hint": hint, "arms": outcomes})
    assert core.snapshot() == snapshot
    return {
        "seed": seed,
        "width": 256,
        "rows": rows,
        "first_read_ms": cold,
        "full_parity": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = [run(seed) for seed in (9851, 9857, 9871)]
    rows = [r for case in cases for r in case["rows"]]
    totals = {}
    for arm in rows[0]["arms"]:
        first = [] if arm in ("initial", "eight") else ["initial"]
        totals[arm] = {
            "status": dict(Counter(r["arms"][arm]["status"] for r in rows)),
            "measured_facets": sum(
                8
                if arm == "eight"
                else 4 + int(bool(first) and r["arms"][arm]["ms"] > 0)
                for r in rows
            ),
            "pages": sum(r["arms"][a]["pages"] for r in rows for a in [*first, arm]),
            "ms": round(
                sum(r["arms"][a]["ms"] for r in rows for a in [*first, arm]), 3
            ),
        }
    args.out.write_text(
        json.dumps({"cases": cases, "totals": totals}, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
