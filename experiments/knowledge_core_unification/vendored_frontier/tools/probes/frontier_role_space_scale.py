"""Synthetic kernel stress tests only. No native speech or Ziwago states."""
from __future__ import annotations

import math
from pathlib import Path
import argparse

import numpy as np

from tools.probes.frontier_factor_tables import table
from tools.probes.frontier_role_space import DIM, RoleTensor, rows


def tilt(x, angle, rng):
    n = rng.normal(size=DIM)
    n = rows(n-x*(x @ n))
    return math.cos(math.radians(angle))*x + math.sin(math.radians(angle))*n


def measure(n, repeated, *, width=8, queries=128):
    rng = np.random.default_rng(334000+n)
    x = rows(rng.normal(size=(n, width, DIM)))
    if repeated:
        # A Cartesian product of repeated identities. Either cue alone ties.
        m = math.isqrt(n)
        if m*m != n:
            raise ValueError("need a square panel")
        x[:, 0] = x[np.arange(n)//m, 0].copy()
        x[:, 1] = x[np.arange(n)%m, 1].copy()
    memory = RoleTensor(x)
    sample = rng.integers(0, n, size=queries)
    result = []
    for angle in (0, 15, 30, 35, 40):
        for count in (1, 2):
            correct = wrong = ambiguous = missing = 0
            cosines, supports = [], []
            for i in sample:
                cue = {a: tilt(x[i, a], angle, rng) for a in range(count)}
                z = memory.read(cue, width-1)
                if z.status == "addressed":
                    correct += int(z.row == i)
                    wrong += int(z.row != i)
                    cosines.append(float(x[i, -1] @ z.direction))
                    supports.append(z.support)
                else:
                    ambiguous += int(z.status == "ambiguous")
                    missing += int(z.status == "missing")
            result.append([n, "repeated" if repeated else "unique", angle, count, correct, wrong,
                           ambiguous, missing, *(f"{np.median(v):.5f}" if v else "—"
                                                 for v in (supports, cosines))])
    return result


def render():
    out = ["# Synthetic stress test of the role tensor", "",
           "These are controlled unit vectors in 64 dimensions. No Ziwago instance, "
           "speaker or learned vocabulary enters this diagnostic. It measures the address "
           "kernel and interference in the weighted contraction. It cannot establish the "
           "memory capacity or speech quality of a trained organism.", "",
           "Eight roles per event. Each cell has 128 sampled queries with replacement. "
           "The last role is requested. In repeated mode the first two roles form a "
           "Cartesian product. Either alone occurs in 8 or 32 rows. Together they are unique. "
           "Perturb each cue by an exact angle in a random orthogonal direction. At 40° "
           "the intended row necessarily fails the .80 minimum cosine. A 40° rejection "
           "is expected by construction. A fallback leaves speech to the native route.", "",
           "Mass is the median normalized weight on the chosen row. Cosine is the median "
           "alignment with the clean target code. Both use addressed cases only. An empty "
           "denominator is marked with a dash. The clean input vectors are random and "
           "approximately orthogonal, unlike many real lexical codes.", ""]
    table(out, ["Events", "Cues", "Angle", "Count", "Correct", "Wrong", "Ambiguous", "Missing",
                "Mass", "Cosine"], [r for n in (64, 1024) for repeated in (False, True)
                                    for r in measure(n, repeated)])
    out.extend(["The factor array alone uses 1,024 × 8 × 64 binary64 entries, or 4 MiB. "
                "Temporary buffers, vocabulary and runtime are additional. A hypothetical dense "
                "64⁸ array would require 2 PiB at the same precision. No dense tensor is allocated. "
                "The present implementation still scans the event rows. The comparison is "
                "against literal dense materialization, not a claim about optimized indexes.", "",
                "Reproduce with NumPy from the repository root.", "",
                "    python -m tools.probes.frontier_role_space_scale --out SCALE.md", ""])
    return "\n".join(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.parse_args().out.write_text(render(), encoding="utf-8")
