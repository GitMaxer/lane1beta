"""03.3.3. Two lexical curricula, real full-vocabulary paired Flat retrieval."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from tools.probes.frontier_bidirectional import ARMS, apply
from tools.probes.frontier_bidirectional_panel import (
    NEGATIVES, PHASES, SEEDS, WORDS, lexical, panel, schedule)
from tools.probes.frontier_factor_native import PIN
from tools.probes.frontier_geometry_contract import distance
from tools.probes.frontier_geometry_native import (
    Flat, ExternalEvaluationBackupCache, STAGES, capture, case, hook, pair,
    require, train_wave, vector)
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, check_vocab, digest, source_identity, verify_source_identity)

LAYERS = ("decoder_query", "presented_mesh_input", "l5", "decoder_read")


def emit(stage, **fields):
    print("FRONTIER0333 " + json.dumps(dict(stage=stage, **fields),
                                      sort_keys=True, allow_nan=False), flush=True)


@contextmanager
def transport(core, prompt, arm):
    original = core._decoder_query
    rec = {}

    def encode(text):
        return tuple(vector(core.get_vec64(t)) for t in core.encode_text(text))

    def pool(q, poles):
        require(not rec, "duplicate native aggregation")
        base = original(q, poles)
        tick = int(core.chemistry.tick)
        result, route = apply(vector(base), prompt, arm, encode)
        out = base.new_tensor(result.vector) if result.applied else base
        require(int(core.chemistry.tick) == tick, "intervention advanced physical clock")
        require(math.isclose(float(out.norm()), float(base.norm()), rel_tol=1e-6,
                             abs_tol=1e-8), "residual changed query magnitude")
        rec.update(before=vector(base), chosen=vector(out), poles=tuple(map(vector, poles)),
                   route=route, residual=result.residual_norm, applied=result.applied)
        return out

    with hook(core, "_decoder_query", pool):
        yield rec
    require("chosen" in rec, "native query was not observed")


def probe(core, c, ids, cache, arm):
    with transport(core, c.prompt, arm) as t:
        row = capture(core, c, ids, cache, "native")
    require(t["chosen"] == row["layers"]["decoder_query"], "observed query disagrees")
    return row, t


def observation(r):
    return dict(decisions=r["decision_ids"], output=r["output"], ticks=r["physical_ticks"],
                frames=r["first_physical_frames"], eventful=r["meta"]["eventful"],
                eventless=r["eventless_decisions"], ca3=r["meta"]["ca3_pole_indices"])


def scores(r):
    return dict(target=r["target"], exact=r["exact_eos"], rank=r["first_rank"])


def lexicon(core, phase, words, ids, tests, arm):
    origin = digest(core)
    records = {}
    with ExternalEvaluationBackupCache() as cache:
        for word in words:
            for variant in (0, 2):
                c = tests[word, variant]
                r, t = probe(core, c, ids, cache, arm)
                require(not t["applied"], "lexical cue should be inactive")
                records[word, variant] = r
                emit("lexical", phase=phase, arm=arm, word=word, variant=variant,
                     active=t["applied"], **scores(r), **observation(r))
    require(digest(core) == origin, "lexical controls changed owner")
    return records


def angles(r, other):
    return {k: distance(r["layers"][k], other["layers"][k]).cosine_distance for k in LAYERS}


def gap(core, r, foil):
    """Post-generation competitor diagnostic on an already observed read."""
    x = r["layers"]["decoder_read"]
    if x is None:
        return None
    loop = core.spiking_language_loop
    W, index = loop.w_projector, loop.token_to_col
    a, b = [vector(W[:, index[t]]) for t in (r["target"], foil)]
    return math.fsum(v*(i-j) for v, i, j in zip(x, a, b, strict=True))


def evaluate(core, phase, trials, cases, ids, labels, lex, arm, stock):
    origin = digest(core)
    records, receipts = {}, {}
    with ExternalEvaluationBackupCache() as cache:
        for trial in trials:
            key = trial.key
            r, t = probe(core, cases[key], ids, cache, arm)
            records[key], receipts[key] = r, t
            if stock:
                old, st = stock[0][key], stock[1][key]
                require(t["poles"] == st["poles"] and t["before"] == st["before"]
                        and r["meta"]["ca3_pole_indices"] == old["meta"]["ca3_pole_indices"]
                        and r["token_ids"] == old["token_ids"]
                        and all(r["layers"][k] == old["layers"][k] for k in STAGES[:3]),
                        "upstream state mismatch")
                if not t["applied"]:
                    require(r == old, "no-op output mismatch")
            foil = labels[trial.foil]
            emit("case", phase=phase, key=key, arm=arm, prompt=trial.prompt,
                 **observation(r), **scores(r), route=t["route"], residual=t["residual"],
                 applied=t["applied"], base_norm=math.hypot(*t["before"]),
                 query_norm=math.hypot(*t["chosen"]), foil=foil, gap=gap(core, r, foil),
                 to_target=angles(r, lex[trial.target, 2]), to_foil=angles(r, lex[trial.foil, 2]))
        for trial in (trials[0], trials[-1]):
            k = trial.key
            require(probe(core, cases[k], ids, cache, arm) == (records[k], receipts[k]),
                    "repeat mismatch")
            emit("repeat", phase=phase, arm=arm, key=k, exact=True)
    require(digest(core) == origin, "paired evaluation changed owner")
    for trial in trials:
        if trial.swap or trial.order:
            continue
        def other(swap, order):
            return records[f"{trial.family}.{swap}.{order}.{trial.source}.{trial.focus}"]
        r = records[trial.key]
        emit("geometry", phase=phase, key=trial.key, arm=arm,
             reorder=angles(r, other(0, 1)), swap=angles(r, other(1, 0)),
             both=angles(r, other(1, 1)), inverse=angles(r, records[trial.mate]))
    emit("panel", phase=phase, arm=arm, total=len(records),
         exact=sum(r["exact_eos"] for r in records.values()),
         events=sum(r["meta"]["eventful"] for r in records.values()), restored=True)
    return records, receipts


def negatives(core, ids):
    """Unscored free rollouts. A dummy observation label is discarded."""
    origin = digest(core)
    with ExternalEvaluationBackupCache() as cache:
        for key, prompt in NEGATIVES.items():
            c = case(core, key, prompt, WORDS[0])
            r, t = probe(core, c, ids, cache, "dual")
            baseline = "stock" if t["route"]["status"] == "unsupported" else "query"
            other, _ = probe(core, c, ids, cache, baseline)
            emit("negative", key=key, prompt=prompt, route=t["route"], baseline=baseline,
                 same=r == other, active=t["applied"], base=observation(other), **observation(r))
    require(digest(core) == origin, "negative controls changed owner")


def study(core, ids, labels, tests):
    for block, (phase, words) in enumerate(PHASES.items()):
        trials = list(panel(phase))
        cases = {t.key: case(core, t.key, t.prompt, t.target) for t in trials}
        require(len({tuple(core.encode_text(c.prompt)) for c in cases.values()}) == len(trials),
                "duplicate tokenized prompt")
        for wave in range(1, 4):
            seq = [pair(core, tests[w, v]) for w, v in schedule(phase, wave)]
            tick = int(core.chemistry.tick)
            r = train_wave(core, seq, 3*block+wave)
            emit("train", phase=phase, wave=wave, presentations=len(seq),
                 ticks=int(core.chemistry.tick)-tick, mesh=r["spiking_token_updates"],
                 dendritic=r["readout_token_updates"])
        owner = digest(core)
        lex = lexicon(core, phase, words, ids, tests, "stock")
        stock = None
        for arm in ARMS:
            result = evaluate(core, phase, trials, cases, ids, labels, lex, arm, stock)
            if arm == "stock":
                stock = result
        restored = lexicon(core, phase, words, ids, tests, "dual")
        require(lex == restored and digest(core) == owner, "lexical controls or owner changed")
        emit("block", phase=phase, restored=True, inactive_equal=True, owner=owner)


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
    emit("start", seed=seed, pin=PIN, source=identity, arms=ARMS, vocab=50257,
         shape=[4, 256], phases=list(PHASES))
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
        require(len(set(labels.values())) == len(WORDS), "lexical overlap")
        emit("labels", mapping=labels)
        study(core, ids, labels, tests)
        negatives(core, ids)
        check_vocab(core, ids)
        verify_source_identity(identity, source_identity())
        emit("end", seed=seed, restored=True, installed=False, total=320)
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = cli.parse_args()
    run(args.assets, args.seed)
