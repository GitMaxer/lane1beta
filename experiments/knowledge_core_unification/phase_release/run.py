"""Disposable Flat owners. Only the experiment installs temporary, scoped hooks."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

import design
import inventory as panel
import native
from native import EOS, hook, observer, require, sha, vector
from prompts import SILENT, unit
from resonance import Field, bind, sham


def emit(stage, **fields):
    print("PHASE338 "+json.dumps(dict(stage=stage, **fields), sort_keys=True,
                                  separators=(",", ":"), allow_nan=False), flush=True)


def sense(core, prompt, bank, encode, training):
    # No pause vector for silence or for an unlicensed slot.
    dirs, info = ([], []) if prompt == SILENT+"?" else native.direction(
        core, prompt, bank, encode, training=training)
    pulses = [(s["span"][0], x) for x, s in zip(dirs, info, strict=True)
              if x is not None and s["status"] == "QUALIFIED"]
    return Field(*bind(pulses)), info, dirs


class Session:
    def __init__(self, field, arm):
        self.field, self.arm = field, arm
        self.last = None
        self.feedback = None

    def step(self, core, prefix, pos, call, *, external=None):
        require(pos == len(prefix), "prefix position")
        rec = dict(pos=pos, prefix=list(prefix))
        if self.last is not None:
            require(rec["prefix"][:-1] == self.last and len(prefix) == len(self.last)+1,
                    "no prefix advance")
            control = self.arm if self.arm in ("clock", "global") else "local"
            rec["credit"] = self.field.commit(self.feedback, control)
        else:
            require(not prefix, "nonempty initial prefix")
        self.last = list(prefix)
        transmit = core._transmit_temporal_vector

        def intervene(mixed):
            require("peak" not in rec, "duplicate mixture")
            m = unit(vector(mixed))
            live, held, diagnostics = self.field.read(m)
            candidate = live
            scale = 1.
            if self.arm == "hold":
                candidate = held
            elif self.arm == "sham":
                candidate = sham(held, live)
            elif self.arm == "attenuate":
                candidate, scale = held, .25+.75*diagnostics["gain"]
            elif self.arm == "raw":
                candidate = m
            elif external is not None:
                require(self.arm == "external", "unexpected cue")
                candidate = unit(m + 6.*external)
            norm = float(mixed.norm())
            actual = mixed if self.arm == "raw" else mixed.new_tensor(candidate*(scale*norm))
            z = unit(vector(actual))
            error = abs(float(actual.norm())-scale*norm)
            require(error < 3e-6 and np.linalg.norm(z-candidate) < 3e-6, "post-cast mismatch")
            if self.arm == "sham":
                require(abs(float(held @ (live-z))) < 3e-6, "unmatched rotation")
            encoded = transmit(actual)
            self.feedback = vector(encoded)
            rec.update(diagnostics, scale=scale, norm_error=error, mixture=sha(m), delivered=sha(z),
                       encoded=sha(self.feedback), hold_live=float(held @ live),
                       hold_actual=float(held @ z), raw_actual=float(m @ z))
            return encoded

        with hook(core, "_language_apical_context", lambda *a, **k: None), \
             hook(core, "_transmit_temporal_vector", intervene):
            result = call()
        require("peak" in rec, "missing mixture")
        rec["event"] = bool(core.spiking_language_loop.last_spike_nonzero)
        return result, rec


def teach(core, items, labels, bank, encode, wave):
    pairs = [native.TokenizedDialogPair("ordered337/"+t.key, core.encode_text(t.prompt),
                                        [labels[v] for v in t.answer]) for t in items]
    prepare, components = core._prepare_language_query, core._language_token_components
    loop, ro = core.spiking_language_loop, core.dendritic_plateau_readout
    learn, register, imprint = loop.learn, ro.register_episode_trace, ro.imprint_response_batch_vectorized
    records, traces, seen, pending = [], [], [], []

    def start(prompt, *a, **k):
        field, sources, dirs = sense(core, prompt, bank, encode, True)
        require(dirs and all(d is not None for d in dirs), "unqualified teacher")
        seen.append((prompt, sources, dirs, Session(field, "live")))
        return prepare(prompt, *a, **k)

    def store(*a, memory_query_vecs, **k):
        # Store addresses in the training batch only. Never replace the decoder query.
        addresses = []
        for q, (_, _, dirs, _) in zip(memory_query_vecs, seen, strict=True):
            address = unit(sum((.75**i)*v for i, v in enumerate(dirs)))
            addresses.append(q.new_tensor(address)*q.norm())
        return imprint(*a, memory_query_vecs=addresses, **k)

    def step(q_vec, prefix, pos, *a, **k):
        require(not pending, "unconsumed prediction")
        result, rec = seen[-1][-1].step(core, prefix, pos,
                                         lambda: components(q_vec, prefix, pos, *a, **k))
        pending.append((len(seen)-1, rec, result[0]["spiking"].detach()))
        return result

    def write(out, target, ids, *a, **k):
        item, rec, logits = pending.pop()
        prediction = native.score(logits, int(target), EOS) if rec["event"] else None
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
    with hook(core, "_prepare_language_query", start), hook(ro, "imprint_response_batch_vectorized", store), \
         hook(core, "_language_token_components", step), hook(loop, "learn", write), \
         hook(ro, "register_episode_trace", trace):
        stats = native.train_wave(core, pairs, wave)
    require(not pending and [r[0] for r in seen] == [t.prompt for t in items], "teacher chronology")
    require(len(records) == sum(len(t.answer)+1 for t in items), "teacher coverage")
    require(len(traces) == len(items), "actual CA3 registrations")
    emit("wave", wave=wave, tasks=[t.key for t in items], sources=[s[1] for s in seen], records=records,
         ticks=int(core.chemistry.tick)-tick, traces=traces, writes=stats["spiking_token_updates"],
         dendritic=stats["readout_token_updates"])


def measure(core, ids, cache, labels, trial, bank, encode, arm):
    paths, scores, evidence = [], [], []
    dist = core._language_token_distribution
    prompt = trial.prompt

    def route(base, text, unused, encoder):
        require(text == prompt and not evidence, "wrong or repeated request")
        field, sources, _ = sense(core, text, bank, encode, False)
        evidence.append((Session(field, arm), sources))
        return native.Plan(base, base, {})

    def query(q_vec, prefix, pos, *a, **k):
        require(pos == len(paths), "free chronology")
        session, sources = evidence[0]
        # Only the explicitly assisted comparator has a length switch.
        external = encode("pause") if arm == "external" and pos >= len(sources) else None
        result, rec = session.step(core, prefix, pos, lambda: dist(q_vec, prefix, pos, *a, **k),
                                   external=external)
        paths.append(rec)
        scores.append(result[1].detach().clone())
        return result

    probe = native.Probe("probe", "fallback", prompt, ())
    with hook(observer, "plan", route), hook(core, "_language_token_distribution", query):
        out = observer.measure(core, ids, cache, {}, probe, "stock")
    expected = None if trial.answer is None else [labels[v] for v in trial.answer]+[EOS]
    for i, (path, logits, step) in enumerate(zip(paths, scores, out["steps"], strict=True)):
        require(path["event"] == step["event"] and path["prefix"] == out["ids"][:i], "free prefix")
        if path["event"]:
            require(int(logits.argmax()) == step["winner"], "physical decision")
            if expected is not None and i < len(expected):
                path["score"] = native.score(logits, expected[i], EOS)
        step.pop("query")
        path.update(step)
    return dict(key=trial.key, prompt=prompt, expected=expected, paths=paths, sources=evidence[0][1],
                **{k: out[k] for k in ("ids", "output", "ticks", "receipt", "upstream", "finish", "ca3")})


def run(root, seed, mode):
    panel.validate()
    for name, known in native.LOCAL_ASSET_SHA.items():
        require(hashlib.sha256((root/"data"/"gpt2"/name).read_bytes()).hexdigest() == known, "assets")
    identity = native.source_identity()
    require(bool(identity["source_checkout_sha"]) and identity["source_checkout_tracked_dirty"] is False,
            "dirty source")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    emit("start", seed=seed, mode=mode, actor=panel.FIRST[seed], source=identity,
         shape=[4, 256], vocab=50257, torch=torch.__version__, numpy=np.__version__)
    core = native.Flat(root=root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(4, 256),
                       speech_representation="coincidence", collect_telemetry=False)
    try:
        ids = list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        native.check_vocab(core, ids)
        labels = {w: observer.case(core, w, "Repeat "+w+"?", w).target for w in design.VALUES}
        require(len(set(labels.values())) == 4 and core.eos_token_id == EOS, "unique singletons")
        core.encode_text(observer.WORDS[0])
        dictionary = {}
        for word in (*design.PEOPLE, "pause"):
            dictionary[word] = unit(np.mean([vector(core.get_vec64(t)) for t in core.encode_text(word)], axis=0))
        encode = dictionary.__getitem__
        with core.evaluation_context():
            for mid in (True, False):
                for _, _, _, ts in panel.blocks(mode, seed, mid):
                    for t in ts:
                        prompt_ids = core.encode_text(t.prompt)
                        require(not set(prompt_ids).intersection(labels.values())
                                and core.decode_tokens(prompt_ids).strip() == t.prompt, "literal questions")
        emit("init", owner=native.digest(core), labels=labels, axes={w: sha(x) for w, x in dictionary.items()})
        banks = dict(normal=native.observations(), revoke=native.observations(revoke=True))
        total = 0

        def evaluate(block, arm, source, ts):
            nonlocal total
            owner = native.digest(core)
            with native.ExternalEvaluationBackupCache() as cache:
                for i, t in enumerate(ts):
                    def read():
                        if arm == "stock":
                            return native.measure(core, ids, cache, labels, t, None, encode, "off", "unforced")
                        if mode == "legacy":
                            return native.measure(core, ids, cache, labels, t, banks[source], encode, "aligned", arm)
                        return measure(core, ids, cache, labels, t, banks[source], encode, arm)
                    row = read()
                    emit("speech", block=block, **row)
                    total += 1
                    if i == 0:
                        require(row == read(), "unstable repeat")
            require(native.digest(core) == owner, "owner drift")
            emit("block", block=block, owner=owner, count=len(ts), restored=True, repeat=ts[0].key)

        for wave in range(1, 25):
            items = panel.schedule(seed, wave)
            if mode == "legacy":
                with hook(native, "emit", emit):
                    native.teach(core, items, labels, banks["normal"], encode, wave, "focus")
            else:
                teach(core, items, labels, banks["normal"], encode, wave)
            if wave in (12, 24):
                for args in panel.blocks(mode, seed, wave == 12):
                    evaluate(*args)
        native.check_vocab(core, ids)
        native.verify_source_identity(identity, native.source_identity())
        emit("end", owner=native.digest(core), total=total, installed=False, restored=True)
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--seed", required=True, type=int, choices=tuple(panel.SOURCE))
    cli.add_argument("--mode", required=True, choices=panel.MODES)
    args = cli.parse_args()
    run(args.assets, args.seed, args.mode)
