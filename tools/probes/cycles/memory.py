"""Keep first and recent physical examples without giving older items more mass."""
from __future__ import annotations

from dataclasses import replace

import torch

from tools.probes.native_full_vocab_retention import Case
from tools.probes.swr.priority import measured_response
from tools.probes.swr.run import curriculum
from ziwago.organism.trainer_handoff import data_sha256


def reference(rows, eos):
    """Sufficient statistic for forgetting(): the strongest intact response."""
    if len({(r["case_id"], r["family"], r["target"]) for r in rows}) != 1:
        raise ValueError("unmatched history")

    def strength(row):
        ok, _, margins = measured_response(row, eos)
        return min(margins) if ok else -float("inf")

    return max(rows, key=strength)


def lessons(core):
    cases = curriculum(core)
    for i, noun in enumerate(("bus", "toy", "car", "cap")):
        split = "train" if i < 2 else "heldout"
        pair = f"C-{split}-{i%2}"
        for color in ("green", "gold"):
            token, = core.encode_text(color)
            prompt = (f"The {noun} is painted {color}. Report its color." if i % 2 == 0 else
                      f"A {color} {noun} sits here. Name its color.")
            cases.append(Case(f"{pair}-{color}", "C", split, "short", prompt,
                              token, color, pair, -1, -1))
    if (len({tuple(core.encode_text(q.prompt)) for q in cases}) != 24
            or len({q.target for q in cases}) != 6):
        raise ValueError("ambiguous tokenization")
    return cases


def shared_context(first, new):
    """One labelled variation per new item, using the first lesson's opposite noun."""
    if len(first) != 4 or len(new) != 4 or any(q.split != "train" for q in first+new):
        raise ValueError("expected two training sets")
    nouns = {}
    for i in (0, 1):
        nouns[i], = {q.prompt.split()[1+i] for q in first if q.pair.endswith(f"-{i}")}
    result = []
    for q in new:
        i = int(q.pair[-1])
        words = q.prompt.split()
        words[1+i] = nouns[1-i]
        result.append(replace(q, prompt=" ".join(words), key=q.key+"-shared",
                              pair=q.pair+"-shared", contrast="shared"))
    return result


class TraceBank:
    """One lifetime per key. A missing event cannot replace a complete pair."""

    def __init__(self):
        self.items = {}

    def add(self, cases, pairs, tick):
        expected = {q.key: (q.target, 50256) for q in cases}
        if (len(expected) != len(cases) or any(q.split != "train" for q in cases)
                or set(pairs) - set(expected)):
            raise ValueError("unassigned training trace")
        pending = {}
        for key, (x, y) in pairs.items():
            prior = self.items.get(key, [])
            if (y != expected[key] or x.ndim != 2 or x.shape[0] != 2 or x.dtype != torch.float32
                    or not torch.isfinite(x).all() or not (x.norm(dim=1) > 0).all()
                    or (prior and (prior[-1][0] >= tick or prior[-1][2] != y
                                   or prior[-1][1].shape != x.shape))):
                raise ValueError("invalid physical trace")
            # Never pair an onset from one observation with STOP from another.
            if prior and torch.equal(prior[-1][1], x):
                continue
            rows = prior + [(tick, x.detach().clone(), y)]
            pending[key] = rows if len(rows) <= 3 else [rows[0], *rows[-2:]]
        self.items.update(pending)

    def snapshot(self):
        banks = [{}, {}, {}]
        ticks = {}
        for key, rows in self.items.items():
            ticks[key] = [r[0] for r in rows]
            for i, (_, x, y) in enumerate(rows, start=3-len(rows)):
                banks[i][key] = (x, y)
        return banks, dict(ticks=ticks, digest=data_sha256(banks),
                           feature_bytes=sum(x.numel()*x.element_size()
                                             for rows in self.items.values() for _, x, _ in rows))
