"""Serial CPU trials in fresh interpreters. Match initial Flat state before training."""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing
from pathlib import Path
import resource
import time

import numpy as np
import torch

import cohort
import native
import owner
from experiment339 import emit, measure, train
from native import require, sha


def run(core, ids, labels, axes, seed, mode, flip, initial):
    start = time.monotonic()
    require(native.digest(core) == initial, "unmatched child initialization")
    bank = native.observations()
    revoked = native.observations(revoke=True)
    encode = axes.__getitem__
    emit("start", seed=seed, mode=mode, flip=flip, initial=initial, labels=labels,
         axes={w: sha(x) for w, x in axes.items()})
    for wave in range(1, 13):
        train(core, cohort.lessons(seed, wave, flip), labels, bank, encode, wave, mode)
        if wave not in (6, 12):
            continue
        mid = wave == 6
        snapshot = native.digest(core)
        with native.ExternalEvaluationBackupCache() as cache:
            def test(trial, block, policy=mode, feedback="live", rescue="ordinary"):
                source = revoked if trial.key == "revoked" else bank
                rec = measure(core, ids, cache, labels, trial, source, encode, policy, feedback, rescue)
                emit("speech", block=block, **rec)
                return rec

            for trial in cohort.held(seed, mid, flip):
                rec = test(trial, "mid" if mid else "final")
                if mid:
                    continue
                if mode == "bound" and seed in cohort.PRIMARY:
                    for arm in ("unbound", "phase"):
                        alt = test(trial, arm, arm)
                        require(alt["paths"][0] == rec["paths"][0], "onset changed")
                    test(trial, "clock", feedback="clock")
                if (seed in cohort.PRIMARY and len(rec["paths"]) > 1
                        and len(rec["paths"][1]["windows"]) == 2):
                    for turn in ("source", "sham"):
                        alt = test(trial, turn, rescue=turn)
                        require(alt["paths"][0] == rec["paths"][0]
                                and alt["paths"][1]["windows"][0] == rec["paths"][1]["windows"][0],
                                "unpaired recovery")
            if not mid:
                for trial in cohort.negatives():
                    neg = test(trial, "negative")
                    require(all(p["mask"] is None for p in neg["paths"]), "unauthorized key")
                    if mode == "bound" and seed in cohort.PRIMARY:
                        require(neg == test(trial, "fallback", "unbound"), "denied parity")
        require(native.digest(core) == snapshot, "evaluation drift")
        emit("restored", wave=wave, owner=snapshot)
    native.check_vocab(core, ids)
    emit("end", seconds=time.monotonic()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def child(root, seed, mode, flip, expected, pipe):
    with owner.fresh(root, seed) as (core, ids, labels, axes):
        initial = native.digest(core)
        require(expected is None or expected == initial, "different initial export")
        pipe.send(initial)
        pipe.close()
        run(core, ids, labels, axes, seed, mode, flip, initial)


def launch(root, seed, mode):
    identity = native.source_identity()
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in Path(__file__).parent.glob("*.py")}
    emit("setup", seed=seed, mode=mode, torch=str(torch.__version__), numpy=np.__version__,
         source=identity, scripts=hashes, assets=native.LOCAL_ASSET_SHA, vocab=50257, shape=[4, 256])
    policies = (("onset", "contrast") if seed in cohort.FRESH else
                ("unbound", "onset", "contrast") if seed in cohort.CONFIRM else
                ("bound", "unbound") if seed in cohort.PRIMARY else
                ("bound", "unbound", "onset", "shared"))
    require(mode in policies, "unregistered policy")
    ctx = multiprocessing.get_context("spawn")
    initial = None
    for flip in (0, 1):
        parent, writer = ctx.Pipe(duplex=False)
        process = ctx.Process(target=child, args=(root, seed, mode, flip, initial, writer))
        process.start()
        writer.close()
        process.join()
        require(process.exitcode == 0, "native child failed")
        initial = parent.recv()
        parent.close()
        process.close()
    native.verify_source_identity(identity, native.source_identity())
    emit("done", seed=seed, mode=mode, initial=initial)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--seed", required=True, type=int, choices=cohort.FIRST)
    cli.add_argument("--mode", required=True, choices=["bound", "unbound", "onset", "shared", "contrast"])
    args = cli.parse_args()
    launch(args.assets.resolve(), args.seed, args.mode)
