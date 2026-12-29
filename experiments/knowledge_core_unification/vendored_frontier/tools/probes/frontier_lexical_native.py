"""Native 03.3.5 experiment. One isolated instance, training condition and seed."""
import argparse
import hashlib
import json
import random
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from tools.probes import frontier_initiation_native as observer
from tools.probes.frontier_bidirectional_panel import lexical
from tools.probes.frontier_geometry_native import (
    ExternalEvaluationBackupCache, Flat, case, hook, pair, require, train_wave, vector)
from tools.probes.frontier_initiation import Plan
from tools.probes.frontier_lexical import (
    ARMS, COHORTS, SEEDS, Maps, cue_in, distinctive, plan, rows, separate)
from tools.probes.frontier_lexical_panel import SIZE, blocks
from tools.probes.frontier_role_index_contract import trace
from tools.probes.frontier_role_space_panel import WORDS, curriculum
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, check_vocab, digest, source_identity, verify_source_identity)


def emit(stage, **fields):
    print("FRONTIER0335 "+json.dumps(dict(stage=stage, **fields), sort_keys=True,
                                      allow_nan=False, separators=(",", ":")), flush=True)


@contextmanager
def sensory(core, candidates, active):
    """Keep the original input cue available to both CA3 attempts, including fallback."""
    original = core.compute_clause_attractor_poles
    counts = Counter(cues=0, reads=0, changed=0)

    def clause(user_utterance, *args, **kwargs):
        token = cue_in(core.encode_text(user_utterance), candidates)
        if token is None:
            return original(user_utterance, *args, **kwargs)
        counts["cues"] += 1
        stimulus = core.compute_stimulus_vec64
        cue = vector(core.get_vec64(token))

        def transmit(token_ids):
            q = stimulus(token_ids)
            counts["reads"] += 1
            adjusted = separate(vector(q), cue)
            if adjusted is None:
                return q
            counts["changed"] += 1
            out = q.new_tensor(adjusted)
            require(torch.isclose(out.norm(), q.norm(), atol=1e-7, rtol=2e-6).item(), "sensory norm")
            return out

        with hook(core, "compute_stimulus_vec64", transmit):
            return original(user_utterance, *args, **kwargs)

    if active:
        with hook(core, "compute_clause_attractor_poles", clause):
            yield counts
    else:
        yield counts


def experiment(core, seed, cohort, identity):
    ids = list(range(50257))
    core.spiking_language_loop.ensure_tokens(ids)
    check_vocab(core, ids)
    tests = {(w, i): case(core, f"lex.{w}.{i}", lexical(w, i), w,
                           "train" if i < 2 else "heldout")
             for w in WORDS for i in range(3)}
    labels = {w: tests[w, 0].target for w in WORDS}
    require(len(set(labels.values())) == 9 and core.eos_token_id == 50256, "labels")
    candidates = distinctive(core.encode_text(t.prompt) for t in tests.values() if t.split == "train")
    emit("labels", mapping=labels, candidates=sorted(candidates))
    active = cohort == "contrast"
    for wave in range(1, 7):
        seq = [pair(core, tests[w, v]) for w, v in curriculum(wave)]
        tick = int(core.chemistry.tick)
        with sensory(core, candidates, active) as counts:
            updates = train_wave(core, seq, wave)
        emit("train", wave=wave, presentations=len(seq), ticks=int(core.chemistry.tick)-tick,
             mesh=updates["spiking_token_updates"], dendritic=updates["readout_token_updates"],
             sensory=dict(counts), poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]))
    owner = digest(core)
    bank = core.dendritic_plateau_readout.w_ca3_attractors.detach().double().cpu().numpy().copy()
    bank.flags.writeable = False
    emit("trained", owner=owner, poles=len(bank))
    anchors = {lexical(w, 0): w for w in WORDS}
    x, y, upstream, seen = [], [], {}, {}
    maps = None

    def calibrate(base, prompt, arm, encode):
        if prompt in anchors:
            x.append(trace(encode(anchors[prompt])))
            y.append(base)
        return Plan(base, base, {"status": "stock"})

    def read(base, prompt, arm, encode):
        return plan(base, prompt, arm, encode, maps, bank)

    total = 0
    for block, arm, cases in blocks():
        planner = calibrate if block == "before" else read
        with sensory(core, candidates, active and block != "raw") as counts, \
                hook(observer, "plan", planner), ExternalEvaluationBackupCache() as cache:
            for index, t in enumerate(cases):
                row = observer.measure(core, ids, cache, labels, t, arm)
                if block in ARMS:
                    require((row["upstream"], row["ca3"]) ==
                            upstream.setdefault(t.key, (row["upstream"], row["ca3"])), "unpaired queries")
                if block == "before":
                    seen[t.key] = row
                if block == "after":
                    require(all(row[k] == seen[t.key][k] for k in row if k not in ("arm", "route")),
                            "lexical retention")
                emit("response", block=block, **row)
                total += 1
                if index == 0 and block in ARMS:
                    require(observer.measure(core, ids, cache, labels, t, arm) == row, "repeat")
                    emit("repeat", key=t.key, arm=arm, identical=True)
        require(digest(core) == owner, "owner drift")
        emit("block", block=block, sensory=dict(counts), count=len(cases))
        if block == "before":
            require(len(x) == len(y) == 9, "missing anchors")
            maps = Maps.fit(x, y)
            # Held activation is available only to this descriptive comparison.
            diag = {a: [float(maps.apply(a, v)[0] @ target) for v, target in zip(rows(x), rows(y), strict=True)]
                    for a in ("full", "shuffle", "omit", "transport")}
            emit("fit", count=len(x), ridge=.05, cosines=diag,
                 gains=[m.gain for m in maps.transport], prepared_rank=int(np.linalg.matrix_rank(rows(y))))
    require(total == SIZE and digest(core) == owner, "incorrect endpoint")
    check_vocab(core, ids)
    verify_source_identity(identity, source_identity())
    emit("end", seed=seed, cohort=cohort, owner=owner, total=total, restored=True, installed=False)


def run(root, seed, cohort):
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
    emit("start", seed=seed, cohort=cohort, pin=observer.PIN, source=identity,
         arms=ARMS, vocab=50257, shape=[4, 256], study="lexical")
    core = Flat(root=root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(4, 256),
                speech_representation="coincidence", collect_telemetry=False)
    try:
        experiment(core, seed, cohort, identity)
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--cohort", choices=COHORTS, required=True)
    args = cli.parse_args()
    run(args.assets, args.seed, args.cohort)
