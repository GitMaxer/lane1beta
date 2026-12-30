"""One disposable waking fork after a repeated lesson, starting from a trusted night."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from tools.probes.cycles.adaptive import SCHEDULE
from tools.probes.cycles.memory import TraceBank, four_lessons
from tools.probes.cycles.restart import restore_night
from tools.probes.cycles.run import monitor, source, wait_for_sleep
from tools.probes.native_full_vocab_retention import LOCAL_ASSET_SHA, VOCAB_SIZE, check_vocab
from tools.probes.swr.run import Snapshot, measure, owner, teach
from tools.probes.wake.protection import protected_fit, score
from ziwago.organism_core import ZiwagoOrganism


def stored_margins(loop, memory, cases, tick):
    """Only score training inputs actually collected on the immediately preceding wake."""
    if any(q.split != "train" for q in cases):
        raise ValueError("unexpected heldout cue")
    margins = {}
    for q in cases:
        rows = memory.items.get(q.key)
        if rows and rows[-1][0] == tick:
            _, x, y = rows[-1]
            if y != (q.target, 50256):
                raise ValueError("unmatched trace")
            margins[q.key] = score(loop.w_projector, x, y)[0]
    return margins


def interference(before, after):
    """An old sequence fails when either its word or its STOP loses."""
    if (before.keys() != after.keys() or any(len(v) != 2 or not np.isfinite(v).all()
                                            for d in (before, after) for v in d.values())):
        raise ValueError("inconsistent old pairs")
    return [k for k in before if min(before[k]) > 0 >= min(after[k])]


def review(runtime, args, emit):
    core = runtime.core_organism
    ids = list(range(VOCAB_SIZE))
    core.spiking_language_loop.ensure_tokens(ids)
    check_vocab(core, ids)
    cases = four_lessons(core)
    pin = source()
    initial = Snapshot(runtime)
    header = dict(schema="flat.reconsolidation.v1", owner=initial.entry, order=SCHEDULE,
                  seed=args.seed, torch=str(torch.__version__), assets=LOCAL_ASSET_SHA,
                  source=pin, cases=[asdict(q) for q in cases])
    memory, prefix = TraceBank(), io.StringIO()
    n, _, carry = restore_night(args.snapshot, header, runtime, memory, prefix)
    if n not in range(3, 9):
        raise ValueError("expected a snapshot before a repeated lesson")
    family = SCHEDULE[n]
    seen = [q for q in cases if q.family in SCHEDULE[:n]]
    train = [q for q in seen if q.split == "train"]
    older = [q for q in train if q.family != family]
    current = [q for q in train if q.family == family]
    tick = carry["owner"]["tick"]
    emit("restored", schema="flat.review.v1", header=header, nights=n, carry=carry,
         review_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         prefix_sha256=hashlib.sha256(prefix.getvalue().encode()).hexdigest())

    loop = core.spiking_language_loop
    before = stored_margins(loop, memory, older, tick)
    teach(core, current, family, 3*n, emit)
    _, good = monitor(runtime, current, ids, "acquired", emit)
    # This fork isolates the blind spot in the existing early-STOP intervention.
    if len(good) != len(current):
        raise ValueError("review requires a fully acquired repeated lesson")
    memory.add(current, good, tick+360)
    after = stored_margins(loop, memory, older, tick)
    degraded = interference(before, after)
    banks, trace = memory.snapshot()
    fork = Snapshot(runtime)
    emit("interference", before=before, after=after, degraded=degraded, trace=trace, fork=fork.entry)
    # Fit before observing any old free answer. No fresh teacher captures or SWR bonus.
    fit = protected_fit(loop, banks, [], {"cross": {}}, daytime=True) if degraded else None
    changed = owner(runtime)
    if (changed["tick"] != fork.entry["tick"] or changed["outer"] != fork.entry["outer"]
            or changed["projector"] != (fit["after"] if fit else fork.entry["projector"])
            or memory.snapshot()[1] != trace):
        raise RuntimeError("unmatched waking intervention")
    emit("correction", fit=fit, end=changed)
    rest = wait_for_sleep(core)
    emit("rest", name="corrected", samples=rest)
    measure(runtime, seen, ids, "corrected", emit)
    fork.restore()
    control = wait_for_sleep(core)
    if rest != control:
        raise RuntimeError("unmatched waking physiology")
    emit("rest", name="control", samples=control)
    measure(runtime, seen, ids, "control", emit)
    if source() != pin or memory.snapshot()[1] != trace:
        raise RuntimeError("source or memory changed")
    initial.restore()
    emit("complete", restored=owner(runtime))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1877)
    args = parser.parse_args()
    for name, digest in LOCAL_ASSET_SHA.items():
        if hashlib.sha256((args.assets/"data/gpt2"/name).read_bytes()).hexdigest() != digest:
            parser.error("unexpected tokenizer assets")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    start = time.monotonic()
    with args.out.open("x", encoding="utf-8") as out:
        def emit(stage, **data):
            print(json.dumps(dict(stage=stage, seconds=time.monotonic()-start, **data),
                             allow_nan=False, separators=(",", ":")), file=out, flush=True)

        with ZiwagoOrganism(root=args.assets, workers=1, cpu_threads=1, seed=args.seed,
                            auto_load_checkpoint=False, cortical_shape=(4, 256),
                            speech_representation="coincidence") as runtime:
            review(runtime, args, emit)


if __name__ == "__main__":
    main()
