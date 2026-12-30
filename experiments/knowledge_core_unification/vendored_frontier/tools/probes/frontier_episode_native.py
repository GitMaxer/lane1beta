"""03.3.5 secondary experiment. Confirm a contextual factor memory, then ask from memory."""
import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tools.probes import frontier_initiation_native as observer
from tools.probes.frontier_episode import ARMS, Binding, consolidate, echo, plan
from tools.probes.frontier_episode_panel import SEEDS, SIZE, blocks, evidence, schedule
from tools.probes.frontier_geometry_native import (
    ExternalEvaluationBackupCache, Flat, TokenizedDialogPair, case, hook, require, train_wave, vector)
from tools.probes.frontier_lexical_native import emit
from tools.probes.frontier_role_index_contract import trace
from tools.probes.frontier_role_space import residual, rows
from tools.probes.frontier_role_space_panel import WORDS
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, check_vocab, digest, source_identity, verify_source_identity)


def teach(core, wave, labels, encode, pause):
    """Only the timing of the dense query is supplied to the native training path."""
    items = schedule(wave)
    pairs = [TokenizedDialogPair("frontier335/"+t.key, core.encode_text(t.prompt), [labels[w] for w in t.answer])
             for t in items]
    prepare, components = core._prepare_language_query, core._language_token_components
    current, counts = {}, Counter()

    def observe(prompt, *args, **kwargs):
        current["prompt"] = prompt
        return prepare(prompt, *args, **kwargs)

    def phased(q_vec, prefix, pos, *args, **kwargs):
        p = echo(vector(q_vec), current["prompt"], encode, pause)
        require(p.route["status"] == "echo" and pos == len(prefix), "unexpected teaching sequence")
        counts[pos] += 1
        query = q_vec.new_tensor(p.first if pos == 0 else p.later)
        require(torch.isclose(query.norm(), q_vec.norm(), atol=1e-7, rtol=2e-6).item(), "phase norm")
        return components(query, prefix, pos, *args, **kwargs)

    start = int(core.chemistry.tick)
    with hook(core, "_prepare_language_query", observe), hook(core, "_language_token_components", phased):
        updates = train_wave(core, pairs, wave)
    emit("train", wave=wave, presentations=len(pairs), ticks=int(core.chemistry.tick)-start,
         mesh=updates["spiking_token_updates"], dendritic=updates["readout_token_updates"],
         events=[counts[i] for i in range(3)], eventless=updates.get("spiking_eventless_tokens"))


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
    emit("start", seed=seed, pin=observer.PIN, source=identity, arms=ARMS,
         vocab=50257, shape=[4, 256], study="episode")
    core = Flat(root=root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(4, 256),
                speech_representation="coincidence", collect_telemetry=False)
    try:
        ids = list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core, ids)
        labels = {w: case(core, w, "Echo "+w+".", w).target for w in WORDS}
        require(len(set(labels.values())) == 9 and core.eos_token_id == 50256, "labels")
        emit("labels", mapping=labels)

        def encode(w):
            return tuple(vector(core.get_vec64(i)) for i in core.encode_text(w))

        # Fix the neutral direction from input codes before lexical teaching.
        # Neither the assertions nor the demonstrations enter a training wave.
        pause = rows(residual(trace(encode("pause")), [trace(encode(w)) for w in WORDS]))
        for wave in range(1, 11):
            teach(core, wave, labels, encode, pause)
        owner = digest(core)
        emit("trained", owner=owner)
        # Looking up unfamiliar sensory codes can populate lazy encoder state.
        # Only the detached arrays leave the read-only evaluation transaction.
        tick = int(core.chemistry.tick)
        with core.evaluation_context():
            snap = consolidate((key, [trace(encode(w)) for w in words]) for key, words in evidence())
            binder = Binding.from_inputs(snap, WORDS, encode)
        require(digest(core) == owner and int(core.chemistry.tick) == tick, "memory construction drift")
        require(np.allclose(pause, binder.pause, rtol=0., atol=1e-6), "neutral code drift")
        emit("snapshot", confirmed=len(snap.counts), pending=snap.pending, conflicts=snap.conflicts,
             counts=snap.counts, factors=list(snap.memory.factors.shape), restored=True)

        def read(base, prompt, arm, encode):
            return plan(base, prompt, arm, encode, binder)

        total = 0
        upstream, seen = {}, {}
        with hook(observer, "plan", read):
            for block, arm, cases in blocks():
                with ExternalEvaluationBackupCache() as cache:
                    for idx, t in enumerate(cases):
                        row = observer.measure(core, ids, cache, labels, t, arm)
                        u = (row["upstream"], row["ca3"])
                        require(upstream.setdefault(t.key, u) == u, "upstream drift")
                        if block == "before":
                            seen[t.key] = row
                        if block == "after":
                            require(row == seen[t.key], "echo retention")
                        emit("response", block=block, **row)
                        total += 1
                        if idx == 0 and block in ARMS:
                            require(observer.measure(core, ids, cache, labels, t, arm) == row, "repeat")
                            emit("repeat", key=t.key, arm=arm, identical=True)
                require(digest(core) == owner, "owner drift")
        require(total == SIZE, "incomplete panel")
        check_vocab(core, ids)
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
