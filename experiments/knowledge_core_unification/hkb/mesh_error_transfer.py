"""HKB-09: detached, reversible effect updates under frozen sensing.

One topic supplies two paired observations, never a scored query. No corrected
prediction is admitted as a forecast or stored as a measured response.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .contract import encode, require, name
from .mesh_attention import _delta, _frozen, _pin, MetabolicState
from .mesh_benchmark import _rows, _scores, _split
from .mesh_capture import CUT, MODES, digest
from .mesh_error import ErrorAttention, _Sample, ACTIONS
from .mesh_error_benchmark import _live
from .mesh_error_capture import SEEDS, load
from .mesh_memory import MeshMemory, Witness

CONTROLS = ("unchanged", "mean", "nearest")


def _project(keys, query):
    """Least-squares projection onto a closed segment, including collapsed keys."""
    require(type(keys) is np.ndarray and type(query) is np.ndarray
            and keys.shape == (2,64) and query.ndim == 2 and query.shape[1] == 64
            and 1 <= len(query) <= 128 and keys.dtype.kind in "fiu" and query.dtype.kind in "fiu"
            and np.isfinite(keys).all() and np.isfinite(query).all(), "bounded finite projection")
    keys, query = keys.astype(float,copy=False), query.astype(float,copy=False)
    direction = keys[1] - keys[0]
    energy = float(direction @ direction)
    require(np.isfinite(energy), "finite segment energy")
    if energy <= 1e-12:
        return np.full(len(query), 0.5)
    t = (query - keys[0]) @ direction / energy
    require(np.isfinite(t).all(), "finite segment position")
    return np.clip(t, 0.0, 1.0)


def _pilot(reader, outputs):
    """Use only the first eight blocks for addressing, even on an extension."""
    require(type(reader) is ErrorAttention and reader.current(), "current frozen reader")
    model = reader._model
    indices = list(model.routes[0])
    center = model.policy.center[indices]
    scale = np.maximum(model.policy.x[:, indices].std(0), 1e-6)
    keys, forecasts = [], []
    for out in outputs:
        idx, values = zip(*out.measured, strict=True)
        require(out.status == "evaluated" and out.decision.action in ACTIONS
                and list(idx[:8]) == indices
                and tuple(idx) == model.routes[ACTIONS.index(out.decision.action)], "pilot mismatch")
        keys.append(((np.asarray(values[:8]) - center) / scale).ravel())
        forecasts.append(model.decode(_Sample(list(idx), values))[0])
    return _frozen(np.stack(keys)), _frozen(np.stack(forecasts))


class _EffectMemory:
    """One bounded shadow update. No handles to test responses or reader weights."""

    def __init__(self, owner, generation, *, reader=None):
        self._scope = name(owner), name(generation)
        self._epoch = 0
        self._entry = None
        self._issued = None
        # Arithmetic-only fixture mode keeps the original private benchmark
        # helper available. Actual evaluate always binds the current reader.
        require(reader is None or (type(reader) is ErrorAttention and reader.current()
                and (reader._owner,reader._generation) == self._scope and reader._cut == CUT),
                "exact current physical reader")
        self._reader = reader
        self._reader_pin = None if reader is None else reader._evidence

    def _current(self):
        r=self._reader
        require(r is None or (r.current() and r._evidence == self._reader_pin
                and (r._owner,r._generation)==self._scope), "stale frozen reader")

    def _entry_pin(self,keys,errors,pins):
        return _pin([self._scope,self._epoch,self._reader_pin,list(pins),
                     keys.shape,keys.dtype.str,digest(keys),errors.shape,errors.dtype.str,digest(errors)])

    def _checked_entry(self):
        require(self._entry is not None, "revoked update")
        receipt,keys,errors,pins=self._entry
        require(receipt==self._issued==self._entry_pin(keys,errors,pins), "corrupt effect update")
        return self._entry

    def acquire(self, scope, keys, baseline, observations):
        self._current()
        require(scope == self._scope and self._entry is None and self._issued is None, "scope or conflict")
        require(
            type(keys) is np.ndarray and type(baseline) is np.ndarray
            and keys.shape == (2, 64) and baseline.shape == (2, 2, 5, 256)
            and keys.dtype.kind in "fiu" and baseline.dtype == np.dtype("<f8")
            and len(observations) == 4 and np.isfinite(keys).all()
            and np.isfinite(baseline).all(),
            "two support pairs",
        )
        for j, w in enumerate(observations):
            require(
                type(w) is Witness and w.owner == scope[0] and type(w.cut) is int and w.cut == CUT
                and w.context == MODES[j % 2] and w.partition == "support"
                and type(w.shape) is tuple and w.shape == (7, 256)
                and type(w.values) is bytes and len(w.values)==7*256*8
                and np.isfinite(w.array()).all() and np.max(np.abs(w.array()))<=1e6,
                "external paired support",
            )
        a, b, c, d = observations
        require(
            a.source == b.source != c.source == d.source
            and a.group == b.group == c.group == d.group
            and np.array_equal(a.array()[:2], b.array()[:2])
            and np.array_equal(c.array()[:2], d.array()[:2]),
            "unpaired support",
        )
        for w in observations:
            name(w.source);name(w.group)
        if self._reader is not None:
            r=self._reader
            known=tuple(w for mode in MODES for w in r._memory.snapshot(r._owner,mode,r._cut,expected=r._generation))
            known_sources={w.source for w in known};known_groups={w.group for w in known}
            prior_prefixes={np.where(w.array()[:2]==0.,0.,w.array()[:2]).tobytes() for w in known}
            support_prefixes={np.where(w.array()[:2]==0.,0.,w.array()[:2]).tobytes() for w in (a,c)}
            require(not ({w.source for w in observations}&known_sources)
                    and not ({w.group for w in observations}&known_groups)
                    and len(support_prefixes)==2 and not support_prefixes.intersection(prior_prefixes),
                    "support overlaps frozen fit/cal observations")
            # Reconstruct the two support addresses and baseline predictions
            # from their own observed prefixes using the frozen policy, not
            # caller-selected residual keys or an artificial support target.
            outputs=[]
            for w in (a,c):
                session=self._reader.capture(w.owner,w.cut,w.array()[:2],w.source,
                                             expected=self._scope[1])
                outputs.append(session.advance(MetabolicState(1.,0.),expected_pin=session.pin))
            k,p=_pilot(self._reader,outputs)
            require(np.array_equal(k,keys) and np.array_equal(p,baseline),"support key/baseline mismatch")
        measured = np.stack([w.array()[2:] for w in observations]).reshape(baseline.shape)
        errors = _frozen(_delta(measured) - _delta(baseline))
        keys = _frozen(keys)
        require(np.isfinite(errors).all(), "finite effect correction")
        pins=tuple(w.receipt() for w in observations)
        receipt=self._entry_pin(keys,errors,pins)
        self._current()
        self._entry = receipt, keys, errors, pins
        self._issued = receipt
        return receipt

    def read(self, scope, query, baseline, *, expected, mode="segment"):
        self._current()
        require(scope == self._scope and mode in ("segment","mean","nearest","swapped"), "foreign update or mode")
        require(
            type(query) is np.ndarray and type(baseline) is np.ndarray
            and query.ndim==2 and 1<=len(query)<=128 and query.shape == (len(query), 64)
            and baseline.shape == (len(query), 2, 5, 256) and query.dtype.kind in "fiu"
            and baseline.dtype == np.dtype("<f8") and np.isfinite(query).all() and np.isfinite(baseline).all(),
            "invalid paired query",
        )
        if self._entry is None:
            require(expected is None and self._issued is None, "revoked update")
            return baseline.copy()
        receipt, keys, errors, _ = self._checked_entry()
        require(type(expected) is str and receipt == expected, "stale update")
        alpha = _project(keys, query)
        if mode == "mean":
            alpha.fill(0.5)
        elif mode == "nearest":
            alpha = np.where(alpha == 0.5, 0.5, (alpha > 0.5).astype(float))
        elif mode == "swapped":
            alpha = 1 - alpha
        else:
            require(mode == "segment", "unknown projection")
        pair = baseline.copy()
        pair[:, 0] += errors[0] + alpha[:, None, None] * (errors[1] - errors[0])
        require(np.isfinite(pair).all(), "nonfinite effect result")
        self._current()
        return pair

    def allocation(self):
        """Canonical state size, excluding the existing reader and object headers."""
        if self._entry is None:
            return 0, len(encode([self._scope, self._epoch, None]))
        receipt, keys, errors, pins = self._checked_entry()
        return keys.nbytes + errors.nbytes, len(encode([self._scope, self._epoch, receipt,self._reader_pin,pins,self._issued]))

    def revoke(self, receipt):
        self._current()
        require(type(receipt) is str and receipt == self._checked_entry()[0], "stale update")
        self._entry = None
        self._issued = None
        self._epoch += 1


def _folds(scope, keys, forecasts, topics, observed, *, reader=None):
    """Form labels are available only to the privileged offline comparator."""
    require(len(keys)==len(forecasts)==len(topics)==len(observed)
            and 4<=len(keys)<=128 and len(keys)%2==0
            and np.array_equal(topics[::2],topics[1::2])
            and len(set(topics))==len(topics)//2,"complete topic pairs")
    memory = _EffectMemory(*scope,reader=reader)
    results = {k: [] for k in (*CONTROLS, "segment", "swapped", "known_form")}
    targets, interior, restored = [], 0, 0
    sizes = []
    for start in range(0, len(keys), 2):
        support = slice(start, start + 2)
        held = np.flatnonzero(topics != topics[start])
        require(len(held) == len(keys) - 2, "topic leakage")
        query, baseline = keys[held], forecasts[held]
        before = memory.read(scope, query, baseline, expected=None)
        receipt = memory.acquire(
            scope, keys[support], forecasts[support], observed[support].ravel()
        )
        sizes.append(memory.allocation())
        results["unchanged"].append(before)
        for mode in ("mean", "nearest", "segment", "swapped"):
            pair = memory.read(scope, query, baseline, expected=receipt, mode=mode)
            require(np.array_equal(pair[:, 1], before[:, 1]), "changed withdrawal")
            results[mode].append(pair)
        alpha = _project(keys[support], query)
        interior += int(((alpha > 0) & (alpha < 1)).sum())
        # Privileged comparator uses template slots. No template enters read().
        by_form = baseline.copy()
        pairs = np.stack([[w.array()[2:] for w in pair] for pair in observed[support]])
        by_form[:, 0] += (_delta(pairs) - _delta(forecasts[support]))[held % 2]
        results["known_form"].append(by_form)
        memory.revoke(receipt)
        after = memory.read(scope, query, baseline, expected=None)
        require(np.array_equal(after, before), "failed restoration")
        restored += len(held)
        # Scoring only. No value obtained here feeds back into the next fold.
        targets.extend([[w.array()[2:] for w in pair] for pair in observed[held]])
    truth = np.stack(targets)
    predictions = {k: np.concatenate(v) for k, v in results.items()}
    scores = {k: _scores(p, truth) for k, p in predictions.items()}
    measured = _delta(truth)

    def loss_by_support(k):
        x = (_delta(predictions[k]) - measured).reshape(len(sizes), -1)
        return np.linalg.norm(x, axis=1)

    def correct(k):
        return np.sum(_delta(predictions[k]) * measured, axis=(1, 2)) > 1e-10

    prior, updated = correct("unchanged"), correct("segment")
    best = min(scores[k]["effect_error"] or 0.0 for k in CONTROLS)
    gain = None if best == 0 else 1 - scores["segment"]["effect_error"] / best
    return {
        "scores": scores,
        "relative_gain": gain,
        "pass": gain is not None and gain >= 0.05,
        "folds": len(topics) // 2,
        "unique_queries": len(keys),
        "corrected": int((~prior & updated).sum()),
        "lost_correct": int((prior & ~updated).sum()),
        "improved_folds": {
            k: int((loss_by_support("segment") < loss_by_support(k)).sum())
            for k in CONTROLS
        },
        "payload_bytes": max(v for v, _ in sizes),
        "metadata_bytes": max(v for _, v in sizes),
        "interior": interior,
        "restored": restored,
    }


def evaluate(data, meta):
    parts, overlaps = _split(data, meta)
    require(
        all(
            v["repeated_prefixes"] == v["seen_in_previous"] == 0
            and 2 * v["distinct_prefixes"] == v["rows"]
            for v in overlaps.values()
        ),
        "repeated observations",
    )
    owner = meta["owner"]
    base = MeshMemory(owner, 256, CUT, 5, rms=True)
    gen = base.revise(_rows(data, meta), expected=base.generation)
    reader = ErrorAttention(base, owner, CUT, expected=gen)
    held = [w for w in meta["witnesses"] if w["partition"] == "test"]
    topics = np.array([w["topic"] for w in held[::2]])
    require(
        len(topics) == 16 and np.array_equal(topics[::2], topics[1::2])
        and len(set(topics)) == 8,
        "held topics",
    )
    panel = parts["test"]
    sources = [w["prompt_sha"] for w in held[::2]]
    require(len(set(sources)) == len(sources), "duplicated source")
    outputs, _ = _live(reader, owner, gen, panel[:, 0, :2].copy(), sources, meta["probe"])
    keys, forecasts = _pilot(reader, outputs)
    observations = np.array([
        Witness.measured(owner, w["mode"], w["prompt_sha"], w["topic"], "support", CUT, v)
        for w, v in zip(held, panel.reshape(-1, 7, 256), strict=True)
    ], dtype=object).reshape(-1, 2)
    result = _folds((owner, gen), keys, forecasts, topics, observations,reader=reader)
    require(reader.current() and gen == base.generation, "frozen reader drift")
    return {"seed": meta["seed"], "mesh_sha": meta["mesh_sha"], **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    reports = []
    for seed in SEEDS:
        data, meta = load(args.traces / f"mesh-{seed}.npz")
        require(meta["seed"] == seed, "seed mismatch")
        reports.append(evaluate(data, meta))
    args.out.write_text(
        json.dumps(reports, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
