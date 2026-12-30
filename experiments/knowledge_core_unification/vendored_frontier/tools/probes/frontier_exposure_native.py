"""Independent follow-up to 03.3.3 lexical failure. Reuse 03.3.4 native capture."""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch

from tools.probes.frontier_bidirectional_panel import WORDS, lexical
from tools.probes.frontier_exposure import ORDERS, SEEDS, lessons, lexicon, trials
from tools.probes.frontier_geometry_native import (
    ExternalEvaluationBackupCache, Flat, case, pair, require, train_wave)
from tools.probes.frontier_initiation_native import PIN, emit, measure
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, check_vocab, digest, source_identity, verify_source_identity)


def run(root, seed, order):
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
    emit("start", seed=seed, order=order, pin=PIN, source=identity, arms=["axis", "start"],
         vocab=50257, shape=[4, 256])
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
        panel = list(trials())
        require(len({tuple(core.encode_text(t.prompt)) for t in panel}) == len(panel), "duplicate")
        previous, upstream = {}, {}
        total = 0
        for wave in range(1, 7):
            seq = [pair(core, tests[w, v]) for w, v in lessons(order, wave)]
            tick = int(core.chemistry.tick)
            r = train_wave(core, seq, wave)
            emit("train", wave=wave, presentations=len(seq), ticks=int(core.chemistry.tick)-tick,
                 mesh=r["spiking_token_updates"], dendritic=r["readout_token_updates"])
            if wave not in (3, 6):
                continue
            owner = digest(core)
            emit("trained", wave=wave, owner=owner)
            for block in (("middle",) if wave == 3 else ("before", "axis", "start", "after")):
                rel = block in ("axis", "start")
                mode = block if rel else "start" if block == "after" else "stock"
                with ExternalEvaluationBackupCache() as cache:
                    for i, t in enumerate(panel if rel else lexicon()):
                        row = measure(core, ids, cache, labels, t, mode)
                        if rel:
                            up = (row["upstream"], row["ca3"])
                            require(upstream.setdefault(t.key, up) == up, "upstream drift")
                            if i == 0:
                                require(measure(core, ids, cache, labels, t, mode) == row, "repeat")
                                emit("repeat", arm=mode, key=t.key, identical=True)
                        elif wave == 6:
                            obs = {k: v for k, v in row.items() if k not in ("arm", "route")}
                            require(previous.setdefault(t.key, obs) == obs, "lexical drift")
                        emit("response", block=block, **row)
                        total += 1
                require(digest(core) == owner, "owner changed")
        check_vocab(core, ids)
        verify_source_identity(identity, source_identity())
        emit("end", seed=seed, total=total, restored=True, owner=owner, installed=False)
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--order", choices=ORDERS, required=True)
    args = cli.parse_args()
    run(args.assets, args.seed, args.order)
