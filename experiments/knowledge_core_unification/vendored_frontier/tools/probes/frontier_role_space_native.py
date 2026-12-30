"""Exploratory n-ary transfer, with the frozen 03.3.4 native observer."""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch

from tools.probes import frontier_initiation_native as native
from tools.probes.frontier_bidirectional_panel import lexical
from tools.probes.frontier_geometry_native import (
    ExternalEvaluationBackupCache, Flat, case, hook, pair, require, train_wave)
from tools.probes.frontier_initiation import Plan
from tools.probes.frontier_role_index_contract import trace
from tools.probes.frontier_role_space import ARMS, Calibration, plan, rows
from tools.probes.frontier_role_space_panel import SEEDS, WORDS, curriculum, lexical_probes, panel
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, check_vocab, digest, source_identity, verify_source_identity)


def run(root, seed):
    for name, expected in LOCAL_ASSET_SHA.items():
        p = root/"data"/"gpt2"/name
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == expected, "BPE asset")
    identity = source_identity()
    require(bool(identity["source_checkout_sha"]) and identity["source_checkout_tracked_dirty"] is False,
            "dirty source")
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    emit = native.emit
    emit("start", seed=seed, pin=native.PIN, source=identity, arms=ARMS,
         vocab=50257, shape=[4, 256], study="role_space")
    core = Flat(root=root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(4, 256),
                speech_representation="coincidence", collect_telemetry=False)
    try:
        ids = list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core, ids)
        tests = {(w, i): case(core, f"lex.{w}.{i}", lexical(w, i), w,
                               "train" if i < 2 else "heldout")
                 for w in WORDS for i in range(3)}
        labels = {w: tests[w, 0].target for w in WORDS}
        require(len(set(labels.values())) == len(WORDS) and core.eos_token_id == 50256, "labels")
        emit("labels", mapping=labels)
        trials, lex = list(panel()), list(lexical_probes())
        require(len({tuple(core.encode_text(t.prompt)) for t in trials}) == len(trials), "duplicate")
        for wave in range(1, 7):
            seq = [pair(core, tests[w, v]) for w, v in curriculum(wave)]
            tick = int(core.chemistry.tick)
            r = train_wave(core, seq, wave)
            emit("train", wave=wave, presentations=len(seq), ticks=int(core.chemistry.tick)-tick,
                 mesh=r["spiking_token_updates"], dendritic=r["readout_token_updates"])
        owner = digest(core)
        emit("trained", owner=owner)
        source, prepared, seen = [], [], {}
        # Observe both pre-speech activations for the input word in template
        # zero only. No expected ID, response, success flag or rank is read.
        anchors = {lexical(w, 0): w for w in WORDS}

        def calibration_input(base, prompt, arm, encode):
            if prompt in anchors:
                source.append(trace(encode(anchors[prompt])))
                prepared.append(base)
            return Plan(base, base, {"status": "stock"})

        with hook(native, "plan", calibration_input), ExternalEvaluationBackupCache() as cache:
            for t in lex:
                row = native.measure(core, ids, cache, labels, t, "stock")
                seen[t.key] = row
                emit("response", block="before", **row)
        require(len(source) == len(prepared) == 9 and digest(core) == owner, "calibration drift")
        mapping = Calibration.fit(source, prepared)
        emit("calibration", count=len(source), ridge=.05,
             rank=int(np.linalg.matrix_rank(mapping.source)),
             prepared_rank=int(np.linalg.matrix_rank(rows(prepared))),
             cosines=[float(mapping.project(x) @ rows(y)) for x, y in zip(source, prepared, strict=True)])

        def readout(base, prompt, arm, encode):
            return plan(base, prompt, arm, encode, mapping)

        upstream = {}
        total = len(lex)
        # One process, one owner. Restore the observer's original planner even
        # on exception. All rollouts use exactly the same receipt verifier.
        with hook(native, "plan", readout):
            for arm in ARMS:
                with ExternalEvaluationBackupCache() as cache:
                    for i, t in enumerate(trials):
                        if t.task != "relation" and arm == "swap":
                            continue
                        row = native.measure(core, ids, cache, labels, t, arm)
                        up = (row["upstream"], row["ca3"])
                        require(upstream.setdefault(t.key, up) == up, "upstream drift")
                        emit("response", block=arm, **row)
                        total += 1
                        if i == 0:
                            require(native.measure(core, ids, cache, labels, t, arm) == row, "repeat")
                            emit("repeat", arm=arm, key=t.key, identical=True)
                require(digest(core) == owner, "owner drift")
            with ExternalEvaluationBackupCache() as cache:
                for t in lex:
                    if t.key.endswith(".2"):
                        row = native.measure(core, ids, cache, labels, t, "context")
                        require(all(row[k] == seen[t.key][k] for k in row if k not in ("arm", "route")),
                                "withheld lexical drift")
                        emit("response", block="after", **row)
                        total += 1
        check_vocab(core, ids)
        require(digest(core) == owner, "final drift")
        verify_source_identity(identity, source_identity())
        emit("end", seed=seed, total=total, restored=True, owner=owner, installed=False)
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = cli.parse_args()
    run(args.assets, args.seed)
