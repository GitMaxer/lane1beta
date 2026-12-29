"""Segmentation-independent identity and context. This probe ends before CA3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.probes.amnl_flat import bins, load_codec
from tools.probes.amnl_lattice import discover, spans
from tools.probes.amnl_panel import SEEDS, corpus
from ziwago.cognition.language.query_preparation import _ordered_bind
from ziwago.core.sdr import CompositionalVSABPEEncoder


def anchors(raw):
    """Retain every source span, including separators. No answer or assigned semantic role."""
    return [raw[i:j] for i, j, *_ in spans(raw)]


class ContactMap:
    """Feed the existing append-only multidimensional Schema, using causal coordinates.

    Observe a lexical identity, previous non-space item and previous pair member.
    Value zero is the absent predecessor. No categorical role is supplied.
    """

    def __init__(self, schema):
        if schema.a != 3 or schema.counts != [1] * 3:
            raise ValueError("use a fresh three-axis schema with boundary value zero")
        self.schema = schema
        self.values = [{} for _ in range(3)]

    def observe(self, raw):
        history = [None, None]
        for atom in anchors(raw):
            if atom.isspace():
                continue
            row = []
            for axis, key in enumerate((atom, *history)):
                mapping = self.values[axis]
                if key is not None and key not in mapping:
                    mapping[key] = self.schema.add(axis)
                row.append(mapping.get(key, 0))
            yield tuple(row)
            history = [atom, history[0]]


def dual_projection(pieces, projection):
    # Same 8x5 identity codes as the native bridge. Separate them from the signed
    # position transform so a novel prefix need not destroy a familiar identity.
    matrix = np.stack(
        [projection[:, bins(b"\1" + p)].sum(axis=1) for p in pieces]
    ).astype(float)
    unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    identity = unit.sum(axis=0)
    identity /= np.linalg.norm(identity)
    ordered = _ordered_bind(matrix)
    dual = identity + ordered
    return {
        "ordered": ordered,
        "identity": identity,
        "dual": dual / np.linalg.norm(dual),
    }


def groups():
    # Prompts are paired by evaluation code only. No index is in the projection.
    for i in range(8):
        stem = ("Va", "Le", "So", "Nu", "Те", "Ма", "Ро", "Де")[i]
        yield (
            "names",
            [
                stem + s
                for s in (
                    ("la", "le", "li", "lo") if i < 4 else ("ла", "ле", "ли", "ло")
                )
            ],
        )
        yield "numbers", [f"{i}{x}" for x in ("01", "10", "11", "00")]
    yield "negation", ["not", "no", "none", "never"]
    yield "negation", ["не", "ни", "нет", "без"]


def retrieval(split, projection):
    outcomes = []
    for family, items in groups():
        gallery = [
            dual_projection(split(f"{s} arrived".encode()), projection) for s in items
        ]
        for template in ("{} departed", "we met {}"):
            for i, s in enumerate(items):
                prompt = template.format(s)
                query = dual_projection(split(prompt.encode()), projection)
                row = {
                    "family": family,
                    "template": template,
                    "prompt": prompt,
                    "choices": items,
                    "truth": i,
                }
                for key in query:
                    scores = [float(z[key] @ query[key]) for z in gallery]
                    margin = scores[i] - max(v for j, v in enumerate(scores) if j != i)
                    row[key] = {"margin": margin, "hit": bool(margin > 1e-10)}
                outcomes.append(row)
    return outcomes


def run(root, folder):
    torch.set_num_threads(1)
    results = {}
    path = root / "data" / "gpt2"
    for seed in SEEDS:
        projection = CompositionalVSABPEEncoder(
            str(path / "vocab.json"), str(path / "merges.txt"), seed=seed
        ).w_proj.numpy()
        results[seed] = {}
        for name in ("bytes", "GPT2", "BPE", "Unigram", "amnl"):
            model = load_codec(folder, name)

            def split(raw, model=model):
                return [model.units[i] for i in model.encode(raw)]

            results[seed][name] = retrieval(split, projection)
        # Exact byte recovery exposes the very same anchors to any baseline.
        results[seed]["anchors"] = retrieval(anchors, projection)
        trial = model.extend(
            [next(c for c in discover(corpus()) if c.raw == b"amber fox")]
        )
        raw = b"we saw amber fox"
        views = [
            dual_projection(anchors(codec.decode(codec.encode(raw))), projection)
            for codec in (model, trial)
        ]
        if any(not np.array_equal(views[0][k], views[1][k]) for k in views[0]):
            raise ValueError("anchor moved under growth")
    # Shared case list + signed retrieval margins in exactly the same order.
    keys = ("identity", "ordered", "dual")
    compact = {
        "cases": [
            {k: v for k, v in row.items() if k not in keys}
            for row in results[SEEDS[0]]["anchors"]
        ]
    }
    for seed, arms in results.items():
        compact[seed] = {
            name: {k: [round(row[k]["margin"], 8) for row in rows] for k in keys}
            for name, rows in arms.items()
        }
    (folder / "geometry.json").write_text(
        json.dumps(compact, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.root, args.folder)
