"""03.3.6. Isolated native Flat instrumentation, one condition per CPU process."""
from __future__ import annotations

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch

from tools.probes import frontier_continuation as study
from tools.probes import frontier_episode_native as capture
from tools.probes.frontier_geometry_native import hook, require, vector
from tools.probes.frontier_initiation_native import data_sha256
from tools.probes.frontier_role_space import rows
from ziwago.cortex import spiking_language as synapse


def emit(stage, **fields):
    print("FRONTIER0336 "+json.dumps(dict(stage=stage, **fields), sort_keys=True,
                                     allow_nan=False, separators=(",", ":")), flush=True)


def score(logits, target, eos):
    """Observe only. The native speaker has already produced a full distribution."""
    require(logits.shape == (50257,) and torch.isfinite(logits).all().item(), "score domain")
    x = float(logits[target])
    return dict(rank=1+int((logits > x).sum()), winner=int(logits.argmax()),
                target_eos=x-float(logits[eos]),
                margin=x-max(float(logits[:target].max()) if target else -math.inf,
                             float(logits[target+1:].max()) if target < eos else -math.inf))


def adjusted(original, replacement):
    if replacement is None:
        return original
    new = original.new_tensor(replacement)
    require(torch.isclose(new.norm(), original.norm(), rtol=2e-6, atol=1e-7).item(), "norm drift")
    return new


def present(core, components, mode, arm, pause, q, prefix, pos, args, kwargs, *, training):
    """Observe the original and delivered phase separately. No expected output enters this path."""
    require(pos == len(prefix) and pos in (0, 1, 2), "unexpected position")
    deliver = core._transmit_temporal_vector
    query = adjusted(q, study.phase(arm, pos, vector(q), pause))
    direction = rows(vector(query))
    receipt = dict(pos=pos, delivered=data_sha256(vector(query)))
    if training and pos == 1 and mode == "recovery":
        kwargs["mesh_recovery_extra_windows"] = 1

    def transmit(mixed):
        require("before" not in receipt, "multiple token mixtures")
        change = study.focus(mode, pos, vector(mixed), direction) if arm != "stock" else None
        new = adjusted(mixed, change)
        transmitted = deliver(new)
        receipt.update(before=float(rows(vector(mixed)) @ direction),
                       after=float(rows(vector(new)) @ direction), focused=change is not None,
                       encoded=float(rows(vector(transmitted)) @ direction)
                       if float(transmitted.norm()) > 0 else None)
        return transmitted

    with hook(core, "_transmit_temporal_vector", transmit):
        result = components(query, prefix, pos, *args, **kwargs)
    require("before" in receipt, "missing temporal input")
    loop = core.spiking_language_loop
    event = bool(loop.last_spike_nonzero)
    receipt.update(event=event, winners=int(loop.last_mesh_winner_count))
    return result, receipt


def teaching(core, wave, labels, encode, pause, mode, teach):
    """Change only the scalar of the live rank-one projector update, after credit validation."""
    loop = core.spiking_language_loop
    components, learn, update = core._language_token_components, loop.learn, synapse._update_projector
    pending, records = [], []

    def step(q, prefix, pos, *args, **kwargs):
        require(not pending, "unconsumed training prediction")
        result, record = present(core, components, mode, "bound", pause, q, prefix, pos,
                                 args, kwargs, training=True)
        record["extra"] = int((getattr(result[1], "dwell_telemetry", None) or {}).get(
            "recovery_extra_windows_used", 0))
        pending.append((record, result[0]["spiking"].detach()))
        return result

    def plastic(out, target, ids, *args, **kwargs):
        record, logits = pending.pop()
        eos = core.eos_token_id
        factor = study.multiplier(mode, record["pos"], stop=int(target) == eos)
        applied = []

        def write(weights, features, error, gain, **options):
            require(weights is loop.w_projector and not applied, "unexpected projector")
            applied.append(float(gain))
            return update(weights, features, error, gain*factor, **options)

        pre = score(logits, int(target), eos) if record["event"] else None
        with hook(synapse, "_update_projector", write):
            result = learn(out, target, ids, *args, **kwargs)
        require(bool(applied) == bool(result.get("updated")) == record["event"], "credit discrepancy")
        if pre is not None:
            require(pre["winner"] == int(result["predicted_before_update"]), "changed native prediction")
        record.update(target=int(target), pre=pre, factor=factor, gain=applied[0] if applied else None,
                      delta=float(result.get("readout_applied_delta_norm", 0.)),
                      credit_ticks=int(result.get("mesh_credit_event_ticks", 0)),
                      skip=result.get("skip_reason"))
        records.append(record)
        return result

    # The pinned Echo wrapper delivers its phase into step(), which sees no target.
    with hook(core, "_language_token_components", step), hook(loop, "learn", plastic):
        teach(core, wave, labels, encode, pause)
    require(not pending and len(records) == 45, "incomplete teaching")
    for index, record in enumerate(records):
        emit("credit", wave=wave, index=index, **record)


def run(root, seed, mode):
    original_teach, original_plan = capture.teach, capture.plan
    observer = capture.observer
    original_measure = observer.measure
    current = {}

    def teach(core, wave, labels, encode, pause):
        teaching(core, wave, labels, encode, pause, mode, original_teach)

    def plan(base, prompt, arm, encode, binder):
        route = original_plan(base, prompt, "stock" if arm == "stock" else "bound", encode, binder)
        current.update(arm=arm if route.route["status"] in ("addressed", "echo") else "stock",
                       pause=binder.pause)
        return route

    def measure(core, ids, cache, labels, t, arm):
        current.clear()
        components = core._language_token_components
        reads = []

        def probe(instance, q_vec, prefix, pos, *args, **kwargs):
            require(instance is core and pos == len(reads), "unpaired free decision")
            result, record = present(core, components, mode, current["arm"], current["pause"],
                                     q_vec, prefix, pos, args, kwargs, training=False)
            # Delay scoring until the entire native utterance and restoration checks finish.
            reads.append((record, result[0]["mesh_decoder"].detach().clone()))
            return result

        with hook(type(core), "_language_token_components", probe):
            row = original_measure(core, ids, cache, labels, t, arm)
        goal = [labels[w] for w in t.answer]+[core.eos_token_id] if t.task != "fallback" else []
        for (r, logits), s in zip(reads, row["steps"], strict=True):
            require(r["event"] == s["event"], "physical decision mismatch")
            if r["event"]:
                require(int(logits.argmax()) == s["winner"], "native winner drift")
            r["score"] = (score(logits, goal[r["pos"]], core.eos_token_id)
                          if r["event"] and r["pos"] < len(goal) else None)
        row["path"] = [r for r, _ in reads]
        return row

    def report(stage, **fields):
        if stage == "start":
            fields.update(study="continuation", condition=mode)
        emit(stage, **fields)

    # Scope substitutions to the isolated process. Capture keeps the pinned
    # vocabulary, physical observer, evaluation transactions and fingerprint guards.
    with ExitStack() as stack:
        for name, value in (("teach", teach), ("emit", report), ("plan", plan),
                            ("blocks", study.blocks), ("SIZE", study.SIZE), ("ARMS", study.ARMS)):
            stack.enter_context(hook(capture, name, value))
        stack.enter_context(hook(observer, "measure", measure))
        capture.run(root, seed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--condition", choices=study.CONDITIONS, required=True)
    cli.add_argument("--seed", type=int, choices=study.SEEDS, required=True)
    args = cli.parse_args()
    run(args.assets, args.seed, args.condition)
