"""Post-hoc native ablation after observing cue repetition. Small phase only."""
from __future__ import annotations

import argparse
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch

from tools.probes.frontier_bidirectional_native import (
    PIN, emit, gap, lexicon, observation, scores)
from tools.probes.frontier_bidirectional_panel import PHASES, SEEDS, WORDS, lexical, panel, schedule
from tools.probes.frontier_echo import ARMS, intervene
from tools.probes.frontier_transfer import COHORTS, transfer
from tools.probes.frontier_geometry_contract import distance
from tools.probes.frontier_geometry_native import (
    Flat, ExternalEvaluationBackupCache, STAGES, capture, case, hook, pair,
    require, train_wave, vector)
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, check_vocab, digest, source_identity, verify_source_identity)


def measure(core, c, ids, cache, arm):
    original = core._decoder_query
    rec = {}

    def encode(text):
        return tuple(vector(core.get_vec64(t)) for t in core.encode_text(text))

    def pool(q, poles):
        require(not rec, "duplicate aggregation")
        base = original(q, poles)
        tick = int(core.chemistry.tick)
        chosen, info = intervene(vector(base), c.prompt, arm, encode)
        out = base.new_tensor(chosen)
        require(int(core.chemistry.tick) == tick and
                math.isclose(float(out.norm()), float(base.norm()), rel_tol=1e-6, abs_tol=1e-8),
                "clock or norm changed")
        rec.update(before=vector(base), chosen=vector(out), poles=tuple(map(vector, poles)), route=info)
        return out

    with hook(core, "_decoder_query", pool):
        r = capture(core, c, ids, cache, "native")
    require(r["layers"]["decoder_query"] == rec["chosen"], "unobserved delivery")
    return r, rec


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
    emit("start", study="transfer" if seed in COHORTS else "echo", seed=seed, pin=PIN, source=identity, arms=ARMS,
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
        emit("labels", mapping=labels)
        phase, words = "small", PHASES["small"]
        trials = list(panel(phase))
        if seed in COHORTS:
            words, trials = transfer(seed)
        mapping = dict(zip(PHASES[phase], words, strict=True))
        cases = {t.key: case(core, t.key, t.prompt, t.target) for t in trials}
        require(len({tuple(core.encode_text(c.prompt)) for c in cases.values()}) == len(trials),
                "duplicate tokenized prompt")
        for wave in range(1, 4):
            seq = [pair(core, tests[mapping[w], v]) for w, v in schedule(phase, wave)]
            tick = int(core.chemistry.tick)
            r = train_wave(core, seq, wave)
            emit("train", phase=phase, wave=wave, presentations=len(seq),
                 ticks=int(core.chemistry.tick)-tick, mesh=r["spiking_token_updates"],
                 dendritic=r["readout_token_updates"])
        owner = digest(core)
        lex = lexicon(core, phase, words, ids, tests, "stock")
        baseline = {}
        for arm in ARMS:
            records = {}
            with ExternalEvaluationBackupCache() as cache:
                for t in trials:
                    key = t.key
                    r, rec = measure(core, cases[key], ids, cache, arm)
                    if arm == "dual":
                        baseline[key] = r, rec
                    old, st = baseline[key]
                    require(all(rec[s] == st[s] for s in ("before", "poles", "route"))
                            and r["meta"]["ca3_pole_indices"] == old["meta"]["ca3_pole_indices"]
                            and all(r["layers"][s] == old["layers"][s] for s in STAGES[:3]),
                            "upstream or address changed")
                    records[key] = r, rec
                    emit("case", key=key, arm=arm, prompt=t.prompt, route=rec["route"],
                         **observation(r), **scores(r), foil=labels[t.foil],
                         gap=gap(core, r, labels[t.foil]),
                         base_norm=math.hypot(*rec["before"]), query_norm=math.hypot(*rec["chosen"]),
                         rotation=distance(rec["before"], rec["chosen"]).cosine_distance)
                for t in (trials[0], trials[-1]):
                    require(measure(core, cases[t.key], ids, cache, arm) == records[t.key],
                            "echo repeat failed")
                    emit("repeat", arm=arm, key=t.key, exact=True)
            require(digest(core) == owner, "ablation changed owner")
        require(lex == lexicon(core, phase, words, ids, tests, "dual"), "inactive drift")
        check_vocab(core, ids)
        require(digest(core) == owner, "owner changed")
        verify_source_identity(identity, source_identity())
        emit("end", seed=seed, total=64, restored=True, installed=False, owner=owner)
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS+tuple(COHORTS), required=True)
    args = cli.parse_args()
    run(args.assets, args.seed)
