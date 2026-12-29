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


def four_lessons(core):
    cases = lessons(core)
    for i, noun in enumerate(("boat", "sock", "lamp", "coat")):
        split = "train" if i < 2 else "heldout"
        pair = f"D-{split}-{i%2}"
        for color in ("black", "white"):
            token, = core.encode_text(color)
            prompt = (f"The {noun} is painted {color}. Report its color." if i % 2 == 0 else
                      f"A {color} {noun} sits here. Name its color.")
            cases.append(Case(f"{pair}-{color}", "D", split, "short", prompt,
                              token, color, pair, -1, -1))
    if (len({tuple(core.encode_text(q.prompt)) for q in cases}) != 32
            or len({q.target for q in cases}) != 8):
        raise ValueError("ambiguous tokenization")
    return cases


def revised(memory, removals):
    """Remove whole oldest pairs without editing any owner's tensors."""
    if any(k not in memory.items or type(n) is not int or not 1 <= n < len(memory.items[k])
           for k, n in removals.items()):
        raise ValueError("cannot remove a last or unknown pair")
    result = TraceBank()
    result.items = {k: rows[removals.get(k, 0):] for k, rows in memory.items.items()}
    return result


@torch.no_grad()
def propose(loop, memory, replay):
    """Fit on disposable copies so no speculative projector reaches the organism."""
    from copy import copy
    from tools.probes.wake.protection import protected_fit
    from .adaptive import alternatives, choose, margins

    before = data_sha256(loop.w_projector)
    banks, trace = memory.snapshot()
    counts = {k: len(v) for k, v in trace["ticks"].items()}

    def fit(samples):
        shadow = copy(loop)
        shadow.w_projector = loop.w_projector.clone()
        return protected_fit(shadow, samples, replay, {"cross": {}})

    fits = {"history": fit(banks), "recent": fit([{}, {}, banks[-1]])}
    plans = alternatives(counts, margins(fits["history"]), margins(fits["recent"]))
    for mode in plans:
        if mode != "history":
            fits[mode] = fit(revised(memory, plans[mode]).snapshot()[0])
    selected, outcomes = choose(plans, {m: margins(fits[m]) for m in plans})
    if data_sha256(loop.w_projector) != before or memory.snapshot()[1] != trace:
        raise RuntimeError("shadow comparison changed its inputs")
    return dict(projector=before, trace=trace, plans=plans, fits=fits, selected=selected, outcomes=outcomes)
