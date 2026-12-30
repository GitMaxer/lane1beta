"""HKB-01 follow-up. Unseen seeds; check whether reduced precision changes decisions."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from .benchmark import panels, transfer
from .body import KnowledgeBody
from .contract import LABELS
from .example import duplicate, new_body, packet, witness
from .geometry import pack

SEEDS = (6211, 6221, 6233)


def winners(p):
    return p.max(axis=-1, keepdims=True) - p <= 1e-5


def compare(seed, noisy):
    _truth, _, exact = panels(seed, noisy)
    rng = np.random.default_rng(seed + 100)
    samples = rng.dirichlet(np.ones(3), size=64)
    probes = np.vstack([np.eye(3), samples])
    rows = []
    for mode in ("joint512", "half512", "guarded"):
        chart = pack({i: (2, j) for i, j in enumerate(exact)}, mode)
        loss = np.zeros(2, dtype=int)
        max_err = 0.0
        for i, j in enumerate(exact):
            decoded = chart.row(i)[2]
            for a, b in ((j, decoded), (j.T, decoded.T)):
                original = probes @ (a / a.sum(1, keepdims=True))
                actual = probes @ (b / b.sum(1, keepdims=True))
                changed = np.any(winners(original) != winners(actual), axis=1)
                loss += [changed[:3].sum(), changed[3:].sum()]
                max_err = max(max_err, float(np.abs(actual - original).max()))
        # Separately verify predictions using the public HKB path, including
        # Atlas qualification and learned grouping. No caller-supplied table.
        row = transfer(seed, noisy, mode)
        assert row["payload"] == len(chart.payload)
        row.update(
            changed_vertex=int(loss[0]),
            changed_interior=int(loss[1]),
            vertex_probes=64 * 3 * 2,
            interior_probes=64 * len(samples) * 2,
            max_conditional_error=max_err,
            full_precision_rows=chart.full.bit_count()
            if mode == "guarded"
            else 64
            if mode == "joint512"
            else 0,
        )
        rows.append(row)
    return rows


def replay():
    n = 1024
    entities = [f"i{i}" for i in range(n)]
    b = KnowledgeBody(
        "benchmark", entities, {"give": ("agent", "patient")}, codec="adaptive"
    )
    for i in range(n):
        for g in (0, 1):
            b.write(
                witness(
                    f"s{i}-{g}",
                    str(g),
                    event=f"e{i}",
                    left=entities[i],
                    right=entities[(i + 1) % n],
                    context=f"c{i % 16}",
                    before={"agent": [float(k == i % 3) for k in range(3)]},
                    after={"agent": [float(k == (i + 1) % 3) for k in range(3)]},
                )
            )
    raw, blob = b.dumps(), b.snapshot()
    restored = KnowledgeBody.restore(blob)
    assert restored.dumps() == raw
    qs = [packet(entities[i], context=f"c{i % 16}") for i in range(n)]
    equal = sum(b.read(q) == restored.read(q) for q in qs)
    assert equal == n
    return {
        "links": n,
        "journal_bytes": len(raw),
        "compressed": len(blob),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "identical": equal,
    }


def mixed_training(seed):
    """Continuous intra-occurrence distributions without assuming clean labels."""
    rng = np.random.default_rng(seed)
    b = new_body(codec="guarded")
    full = new_body(codec="joint512")
    for i in range(8):
        x, y = [
            {k: rng.dirichlet([0.25, 0.25, 0.25]).tolist() for k in LABELS}
            for _ in range(2)
        ]
        for model in (b, full):
            duplicate(model, f"soft{i}", before=x, after=y)
    error = 0.0
    disagreements = 0
    count = 0
    for _ in range(8):
        x = {k: rng.dirichlet(np.ones(3)).tolist() for k in LABELS}
        for rev in (False, True):
            q = packet("held", micro=x, reverse=rev)
            p, z = [
                np.array([w for _, w, _ in m.predict(q).features]) for m in (b, full)
            ]
            assert p.shape == z.shape == (64, 3)
            disagreements += int(np.sum(np.any(winners(p) != winners(z), axis=1)))
            count += len(p)
            error = max(error, float(np.max(np.abs(p - z))))
    return {
        "seed": seed,
        "n": count,
        "changed": disagreements,
        "max_error": error,
        "guarded": b.allocation()["coordinate_bytes"],
        "joint": full.allocation()["coordinate_bytes"],
    }


if __name__ == "__main__":
    files = sorted(Path(__file__).parent.glob("*.py")) + [
        Path(__file__).with_name("query.json")
    ]
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "sha256": {
                    f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files
                },
                "rows": [
                    r
                    for s in SEEDS
                    for noise in (False, True)
                    for r in compare(s, noise)
                ],
                "continuous": [mixed_training(s) for s in SEEDS],
                "replay": replay(),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
