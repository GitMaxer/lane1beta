"""HKB-05 paired synthetic sensor test of the actual ExperienceCore API.

A and B use one 64D observation. Four known channels carry repeatable
measurements, the other 60 are resampled. This is a fixed test transducer,
not a trained HMCE categorizer, natural text or a native brain state.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..hkb.adaptive_benchmark import ARGS, SEEDS
from ..hkb.body import KnowledgeBody, _receipt
from ..hkb.bound_world import FACETS, HOME, ROLES, report
from ..hkb.contract import LABELS, decode, encode
from ..hkb.lattice import Field
from ..hmce.vsa2_projector.morph_benchmark import Stream
from .experience_core import Experience, ExperienceCore

CHANNELS = list(FACETS[:4])


def transduce(point, channels=CHANNELS):
    rows = []
    for i in channels:
        x = float(point[i])
        triangle = 1 + np.cos(7 * x + np.arange(3) * (2 * np.pi / 3))
        level = round(31.5 * (1 + np.tanh(2 * x)))
        rows.append((i, level, tuple(map(float, triangle / triangle.sum()))))
    return Field(tuple(rows))


def cohort(seed, channels=CHANNELS):
    stream = Stream(seed)
    stream.context = HOME[1]
    ids = [f"scene-{i}" for i in np.random.default_rng(seed + 1).permutation(76)]
    body = KnowledgeBody("shared-sensor", [*ids, "sensor"], {"sense": ROLES})
    core = ExperienceCore(body, "paired-chart", scope=HOME[0])
    parts = []
    probes = []
    count = 0
    for category, n in ((0, 72), (0, 32), (4, 48)):
        samples = stream.samples(category, n)
        part = []
        for j in range(0, n, 2):
            who = ids[count]
            count += 1
            latent = np.asarray(samples[j].point)[channels]
            for sample in samples[j : j + 2]:
                point = np.array(sample.point)
                point[channels] = latent
                field = transduce(point, channels)
                packet = decode(
                    report(
                        "pair-" + who,
                        sample.group,
                        who,
                        {i: p for i, _, p in field.rows},
                    )
                )
                packet["after_levels"] = {LABELS[i]: l for i, l, _ in field.rows}
                part.append(Experience(encode(packet), stream.sensor, point))
            if category == 0 and j % 8 == 0:
                # A third draw of unmeasured channels, held outside acquisition.
                view = np.array(stream.samples(0, 1)[0].point)
                view[channels] = latent
                probes.append((who, tuple(view)))
        parts.append(tuple(part))
    result = core.acquire(HOME[1], stream.sensor, *parts, expected_digest=core.digest())
    assert result["status"] == "joint_acquired" and result["fact_writes"] == 152
    source = decode(parts[0][0].packet)["source"]
    pin = _receipt(core.views()[1]._active[source][0])
    return core, pin, probes


def paired_run(seed, widths=(256, 512)):
    core, pin, probes = cohort(seed)
    before = core.snapshot()
    rows = []
    for width in widths:
        for who, point in probes:
            # Expected identity is used only below, after both reads.
            args = (*ARGS, transduce(point), point)
            full = core.search(*args, width=width, seed=seed, top_k=1)
            indexed = core.search(
                *args, width=width, seed=seed, top_k=1, sealed=True, adaptive_bound=True
            )
            assert not indexed.execution_permitted
            exact = indexed.search
            if exact is not None:
                assert not exact.execution_permitted
                exact = replace(exact, decoded_pages=full.search.decoded_pages)
            assert replace(indexed, search=exact) == full
            status = full.status
            if status == "candidate_only":
                status = "correct" if full.search.candidate[5] == who else "wrong"
            rows.append(
                {
                    "width": width,
                    "status": status,
                    "exact": True,
                    "full": 0 if exact is None else full.search.decoded_pages,
                    "adaptive": 0 if exact is None else indexed.search.decoded_pages,
                }
            )
    assert core.snapshot() == before
    view = probes[0][1]
    cue = transduce(view)
    modes = {"sealed": True, "adaptive_bound": True, "seed": seed}
    far = core.search(*ARGS, cue, [1000.0] * 64, **modes)
    assert far.status == "unknown" and far.search is None
    original = core.search(*ARGS, cue, view, **modes)
    core.revise(revocations=(pin,), expected_digest=core.digest())
    denied = core.search(*ARGS, cue, view, **modes)
    assert denied.status == "stale_navigation" and denied.search is None
    frozen = ExperienceCore.restore(before)
    assert not frozen._indexes and frozen.search(*ARGS, cue, view, **modes) == original
    return {
        "seed": seed,
        "seen": 152,
        "ood": far.status,
        "revoked": denied.status,
        "restored": True,
        "statuses": dict(Counter(r["status"] for r in rows)),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = [paired_run(seed) for seed in SEEDS]
    args.out.write_text(json.dumps(cases, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
