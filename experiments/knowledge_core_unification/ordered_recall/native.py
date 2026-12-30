"""One disposable Flat owner per cell. All changes to behavior are scoped to this probe."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

import design
from access import direction, sha
from evidence import observations
from matched_focus import paired_focus
from prompts import parse, unit
from tools.probes import frontier_initiation_native as observer
from tools.probes.frontier_continuation_native import score
from tools.probes.frontier_geometry_native import (
    ExternalEvaluationBackupCache, Flat, TokenizedDialogPair, hook, require, train_wave, vector)
from tools.probes.frontier_initiation import Plan
from tools.probes.frontier_initiation_panel import Probe
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, check_vocab, digest, source_identity, verify_source_identity)

EOS = 50256


def emit(stage, **fields):
    print("ORDERED337 "+json.dumps(dict(stage=stage, **fields), sort_keys=True,
                                     separators=(",", ":"), allow_nan=False), flush=True)


def rotate(mixed, q, mode, record):
    """The actual analog input, immediately upstream of the temporal codec."""
    m, v = unit(vector(mixed)), unit(vector(q))
    pair = paired_focus(np.asarray(vector(mixed)), v, 1, angle=.125 if mode.startswith("small") else None)
    target = pair.sham if mode.endswith("sham") else pair.aligned
    adjusted = mixed if mode == "off" else mixed.new_tensor(target)
    norm_error = float((adjusted.norm()-mixed.norm()).abs())
    new = unit(vector(adjusted))
    turn = 0. if mode == "off" else pair.radians
    require(norm_error < 3e-6 and abs(float(new @ m)-np.cos(turn)) < 3e-6, "post-cast turn")
    record.update(status=pair.status, turn=turn, norm_error=norm_error, before=float(m @ v),
                  after=float(new @ v), mixture=sha(m), presented=sha(new))
    return adjusted


def deliver(core, base, prefix, pos, dirs, stop, end, turn, call):
    """Select only from actual source clauses and the committed position, never a desired token."""
    require(pos == len(prefix) and 0 <= pos <= 2, "prefix position")
    axis, kind = None, "native"
    if pos < len(dirs):
        axis = dirs[pos]
        if axis is not None:
            kind = "slot"
    elif dirs and all(d is not None for d in dirs):
        if end == "release":
            axis, kind = stop, "release"
        elif end == "hold":
            axis, kind = dirs[-1], "hold"
    q = base if axis is None else base.new_tensor(axis)*base.norm()
    require(bool(torch.isclose(q.norm(), base.norm(), atol=2e-7, rtol=2e-6)), "query norm")
    rec = dict(pos=pos, prefix=list(prefix), origin=kind, delivered=sha(vector(q)))
    with ExitStack() as stack:
        if axis is not None:
            # Exclude direct native trace-to-token hints, even when a unique episode exists.
            stack.enter_context(hook(core, "_language_apical_context", lambda *a, **k: None))
            if pos == 1:
                transmit = core._transmit_temporal_vector

                def change(mixed):
                    require("turn" not in rec, "duplicate mixture")
                    return transmit(rotate(mixed, q, turn, rec))

                stack.enter_context(hook(core, "_transmit_temporal_vector", change))
        result = call(q)
    require(("turn" in rec) == (axis is not None and pos == 1), "missing mixture")
    rec["event"] = bool(core.spiking_language_loop.last_spike_nonzero)
    return result, rec


def teach(core, items, labels, bank, encode, wave, teach_mode):
    pairs = [TokenizedDialogPair("ordered337/"+t.key, core.encode_text(t.prompt), [labels[v] for v in t.answer])
             for t in items]
    prepare, pool = core._prepare_language_query, core._decoder_query
    components, learn = core._language_token_components, core.spiking_language_loop.learn
    register = core.dendritic_plateau_readout.register_episode_trace
    records, traces, seen = [], [], []
    pending = []
    stop = encode("pause")

    def start(prompt, *a, **k):
        dirs, sources = direction(core, prompt, bank, encode, training=True)
        require(all(d is not None for d in dirs), "unqualified teacher")
        seen.append((prompt, dirs, sources))
        return prepare(prompt, *a, **k)

    def bind(q, poles):
        base = pool(q, poles)
        ds = seen[-1][1]
        # Distinguish demonstrations of combinations from the actual single-fact poles.
        addr = ds[0] if len(ds) == 1 else unit(ds[0]+.75*ds[1])
        return base.new_tensor(addr)*base.norm()

    def step(q_vec, prefix, pos, *a, **k):
        require(not pending, "unconsumed prediction")
        result, rec = deliver(core, q_vec, prefix, pos, seen[-1][1], stop, "release",
                              "aligned" if teach_mode == "focus" else "off",
                              lambda q: components(q, prefix, pos, *a, **k))
        pending.append((len(seen)-1, rec, result[0]["spiking"].detach()))
        return result

    def write(out, target, ids, *a, **k):
        item, rec, logits = pending.pop()
        prediction = score(logits, int(target), EOS) if rec["event"] else None
        result = learn(out, target, ids, *a, **k)
        require(bool(result.get("updated")) == rec["event"], "native update")
        if prediction is not None:
            require(prediction["winner"] == int(result["predicted_before_update"]), "native winner")
        records.append(dict(rec, task=item, target=int(target), pre=prediction,
                            ticks=int(result.get("mesh_credit_event_ticks", 0)),
                            delta=float(result.get("readout_applied_delta_norm", 0.)),
                            skip=result.get("skip_reason")))
        return result

    def trace(row, payload):
        status = register(row, payload)
        traces.append(dict(row=int(row), status=status, length=len(payload)))
        return status

    tick = int(core.chemistry.tick)
    with hook(core, "_prepare_language_query", start), hook(core, "_decoder_query", bind), \
         hook(core, "_language_token_components", step), hook(core.spiking_language_loop, "learn", write), \
         hook(core.dendritic_plateau_readout, "register_episode_trace", trace):
        stats = train_wave(core, pairs, wave)
    require(not pending and [r[0] for r in seen] == [t.prompt for t in items], "teacher chronology")
    require(len(records) == sum(len(t.answer)+1 for t in items), "teacher coverage")
    require(len(traces) == len(items), "actual CA3 registrations")
    emit("wave", wave=wave, tasks=[t.key for t in items], sources=[s[2] for s in seen], records=records,
         ticks=int(core.chemistry.tick)-tick, traces=traces, writes=stats["spiking_token_updates"],
         dendritic=stats["readout_token_updates"])


def measure(core, ids, cache, labels, trial, bank, encode, turn, ending):
    paths, scores, evidence = [], [], []
    dist = core._language_token_distribution
    prompt = trial.prompt
    stop = encode("pause")

    def route(base, text, arm, unused):
        require(text == prompt and not evidence, "wrong or repeated request")
        dirs, source = ([], []) if bank is None else direction(core, text, bank, encode, training=False)
        evidence.append((dirs, source))
        return Plan(base, base, {})

    def query(q_vec, prefix, pos, *a, **k):
        require(pos == len(paths), "free chronology")
        result, rec = deliver(core, q_vec, prefix, pos, evidence[0][0], stop, ending, turn,
                              lambda q: dist(q, prefix, pos, *a, **k))
        paths.append(rec)
        scores.append(result[1].detach().clone())
        return result

    # A dummy diagnostic is identical across requests. No evaluation target enters generation.
    probe = Probe(trial.key, "fallback", prompt, ())
    with hook(observer, "plan", route), hook(core, "_language_token_distribution", query):
        out = observer.measure(core, ids, cache, {}, probe, "stock")
    expected = None if trial.answer is None else [labels[v] for v in trial.answer]+[EOS]
    for i, (path, logits, step) in enumerate(zip(paths, scores, out["steps"], strict=True)):
        require(path["event"] == step["event"] and path["prefix"] == out["ids"][:i], "free prefix")
        if path["event"]:
            require(int(logits.argmax()) == step["winner"], "physical decision")
            if expected is not None and i < len(expected):
                path["score"] = score(logits, expected[i], EOS)
        step.pop("query")  # observer sees the original base. The delivered query is recorded above.
        path.update(step)
    return dict(key=trial.key, prompt=prompt, expected=expected, paths=paths, sources=evidence[0][1],
                **{k: out[k] for k in ("ids", "output", "ticks", "receipt", "upstream", "finish", "ca3")})


def run(root, seed, mode):
    counts = design.validate()
    for name, expected in LOCAL_ASSET_SHA.items():
        require(hashlib.sha256((root/"data"/"gpt2"/name).read_bytes()).hexdigest() == expected, "assets")
    identity = source_identity()
    require(bool(identity["source_checkout_sha"]) and identity["source_checkout_tracked_dirty"] is False,
            "dirty source")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    emit("start", seed=seed, mode=mode, source=identity, counts=counts, shape=[4, 256], vocab=50257)
    core = Flat(root=root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(4, 256),
                speech_representation="coincidence", collect_telemetry=False)
    try:
        ids = list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core, ids)
        labels = {w: observer.case(core, w, "Repeat "+w+"?", w).target for w in design.VALUES}
        require(len(set(labels.values())) == 4 and core.eos_token_id == EOS, "unique singletons")
        core.encode_text(observer.WORDS[0])
        dictionary = {}
        for word in (*design.PEOPLE, *design.VALUES, "pause"):
            tokens = core.encode_text(word)
            dictionary[word] = unit(np.mean([vector(core.get_vec64(t)) for t in tokens], axis=0))

        def encode(word):
            return dictionary[word]

        with core.evaluation_context():
            for block, _, _, _, ts in design.blocks():
                for t in ts:
                    encoded = list(core.encode_text(t.prompt))
                    require(core.decode_tokens(encoded).strip() == t.prompt, "nonliteral question")
                    if block != "copy":
                        require(not set(encoded).intersection(labels.values())
                                and all(w not in t.prompt for w in labels), "visible answer")
        emit("init", owner=digest(core), labels=labels, axes={w: sha(x) for w, x in dictionary.items()})
        banks = dict(early=observations(early=True), normal=observations(),
                     revoke=observations(revoke=True), stock=None)
        total = 0

        def evaluate(block, turn, ending, source, ts):
            nonlocal total
            owner = digest(core)
            with ExternalEvaluationBackupCache() as cache:
                for i, t in enumerate(ts):
                    def read():
                        return measure(core, ids, cache, labels, t, banks[source], encode, turn, ending)
                    row = read()
                    emit("speech", block=block, **row)
                    total += 1
                    if i == 0:
                        require(row == read(), "unstable repeat")
            require(digest(core) == owner, "changed owner after block")
            emit("block", block=block, owner=owner, count=len(ts), restored=True, repeat=ts[0].key)

        for wave in range(1, design.WAVES+1):
            teach(core, design.lessons(wave), labels, banks["early" if wave <= 4 else "normal"],
                  encode, wave, mode)
            if wave == 4:
                evaluate("prior", "off", "release", "early", design.prior())
        owner = digest(core)
        emit("trained", owner=owner)
        for args in design.blocks():
            evaluate(*args)
        require(total == counts["responses"] and owner == digest(core), "terminal integrity")
        check_vocab(core, ids)
        verify_source_identity(identity, source_identity())
        emit("end", owner=owner, total=total, restored=True, installed=False)
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--seed", required=True, type=int, choices=design.SEEDS)
    cli.add_argument("--mode", required=True, choices=design.TEACH)
    args = cli.parse_args()
    run(args.assets, args.seed, args.mode)
