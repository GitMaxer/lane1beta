"""Episodic credit under controlled permutations, then native Flat rollouts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import stream_ab as stream, reciprocal_ab as prev
from tools.probes.stream_order import orders
from tools.probes import multiscale_ab as prior, successor_ab as legacy
from tools.probes import native_full_vocab_retention as native
from ziwago.cognition.language.multiscale import fit_contrast_basis
from ziwago.cognition.language.reciprocal import fit_head_context
from ziwago.cognition.language.signed import MIN_DRIVE
from ziwago.organism.trainer_handoff import data_sha256


BASE = "2b3864f6c5345a30f0cfc9c314da5e4a847b67d9"
FAMILIES = {"unseen","idiom","negative","foil"}
ROLL = ("original/B", "jitter_3/A", "jitter_3/B", "jitter_3/C", "jitter_8/A", "jitter_8/B",
        "jitter_8/C", "random/A", "random/B", "place/B")
VARIANTS = ("original","jitter_3","jitter_8","random","place","partial","collision","shift")
PLACES = tuple(f"{side} {site}" for side in ("north","south","west")
               for site in ("tower","bridge","station","garden"))


def inputs(seed):
    """Reuse the previous four permutations exactly. No labels enter Flat."""
    import re
    text,_ = stream.script(seed)
    units = [m.strip() for m in re.findall(r"[^.?]+[.?]",text)]
    assert len(units) == 114
    # Controlled extension: all eight statements AND the distractor share
    # a location. Each individual compass direction and site recurs.
    scenes = {2+9*r+int(r>0)+j:r for r in range(12) for j in range(9)}
    rng = random.Random(seed+8000)
    places = rng.sample(PLACES,len(PLACES))
    prefixes = {i:rng.choice(("By the ", "Inside the ")) for i in scenes}
    absent = set(rng.sample(list(scenes),27))
    permutations = dict(orders(len(units),seed))
    for variant in VARIANTS:
        order = permutations.get(variant,permutations["random"])
        supplied = []
        for i in order:
            sentence = units[i-1]
            if variant not in permutations and i in scenes and not (variant=="partial" and i in absent):
                r = scenes[i]
                if variant == "shift" and len(sentence.split()) == 4 and sentence.startswith("The "):
                    r = (r+1) % len(places)
                place = places[r]
                if variant=="collision":
                    place = place.split()[-1]
                sentence = prefixes[i]+place+", "+sentence[0].lower()+sentence[1:]
            supplied.append(sentence)
        yield variant, order, supplied


def collect(core, seed, variant, order, units, arm):
    # A and B have identical body evidence. In the location extension the
    # historical reader is given a cleaned body, avoiding comma rejection.
    if arm == "A":
        units = [s.split(", ",1)[-1] for s in units]
        units = [s[0].upper()+s[1:] for s in units]
    text = " ".join(units)
    events, batches, start = [], [], 0
    for width in stream.widths(seed,text):
        chunk = text[start:start+width]
        start += width
        if arm == "A":
            row = core.observe_operator_stream(chunk,final=start==len(text))
        else:
            row = core.observe_episodic_stream(chunk,final=start==len(text),revise=arm!="C")
        events.extend(row["events"])
        batches.extend(row.get("batches",[]))
    if hasattr(core,"external_operator_stream") or len(events) != len(units):
        raise RuntimeError("Bad finalization")
    memory = getattr(core,"operator_memory",None)
    return dict(stage=variant+"/"+arm, seed=seed, order=order, units=units,
                events=events,batches=batches,memory=memory,memory_sha=data_sha256(memory))


def acquire(core, seed, path):
    banks = {}
    core.learning_enabled = core.online_learning_enabled = True
    core.configure_online_learning(enabled=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            for variant, order, units in inputs(seed):
                arms = "ABC" if variant in VARIANTS[:4] else "AB"
                for arm in arms:
                    result = collect(core, seed, variant, order, units, arm)
                    legacy.write_line(file, **result)
                    banks[result["stage"]] = result["memory"]
                    if hasattr(core,"operator_memory"):
                        del core.operator_memory
    finally:
        core.configure_online_learning(enabled=False)
        core.learning_enabled = core.online_learning_enabled = False
    return banks


def source():
    info = stream.source()
    order_file = Path(stream.__file__).with_name("stream_order.py").resolve()
    info["files"][order_file.relative_to(ROOT).as_posix()] = legacy.sha(order_file)
    info["files"][Path(__file__).resolve().relative_to(ROOT).as_posix()] = legacy.sha(Path(__file__))
    return info


@torch.no_grad()
def run(core, seed, out, assets, *, protocol=None):
    """Use one native decoder and the same rollback checks across acquisition protocols."""
    if protocol is None:
        protocol = sys.modules[__name__]
    started = time.monotonic()
    files = protocol.source()
    panel,meta,training,heads = stream.build_panel(core)
    cases = [c for c in panel if c.family in FAMILIES]
    if len(cases) != 16:
        raise ValueError("Panel coverage")
    for _,_,sentences in protocol.inputs(seed):
        for sentence in sentences:
            core.encode_text(sentence[:-1])
    ids = tuple(range(native.VOCAB_SIZE))
    if set(core._id_to_token_raw) != set(ids) or core.eos_token_id != 50256:
        raise RuntimeError("Unexpected vocabulary")
    loop = core.spiking_language_loop
    loop.ensure_tokens(ids)
    native.check_vocab(core, ids)
    core.learning_enabled = core.life.learning_enabled = loop.learning_enabled = False
    core.online_learning_enabled = core.dialogue_writes_enabled = False
    core.external_online_learning_allowed = False
    if any(hasattr(core, k) for k in ("reciprocal_context", "multiscale_basis", "operator_memory")):
        raise RuntimeError("Expected disposable owner")
    basis = fit_contrast_basis(core, training)
    context = fit_head_context(core, heads)
    anchor = loop.w_projector.clone()
    w, w_sha = prior.load_fit(seed, anchor)
    initial = native.digest(core)
    ticks = 0
    try:
        core.multiscale_basis, core.reciprocal_context = basis, context
        loop.w_projector.copy_(w)
        fixed = native.digest(core)
        path = Path(out.name).with_name("learning.jsonl")
        banks = protocol.acquire(core,seed,path)
        if native.digest(core) != fixed:
            raise RuntimeError("Training changed unrelated state")
        legacy.write_line(out, kind="config", learning_sha=legacy.sha(path), base=protocol.BASE, seed=seed, source=files, assets=assets,
                          versions=dict(python=platform.python_version(), torch=torch.__version__,
                                        numpy=np.__version__, platform=sys.platform),
                          shape=legacy.SHAPE, vocab=len(ids), eos=core.eos_token_id,
                          max_tokens=legacy.MAX_TOKENS, max_ticks=prior.MAX_TICKS,
                          max_seconds=prior.MAX_SECONDS, policy=legacy.POLICY,
                          threads=torch.get_num_threads(), reference_sha=prior.PINS[seed],
                          anchor=data_sha256(anchor), projector=w_sha, initial=initial, fixed=fixed,
                          calibration=training, basis=basis.tolist(), basis_sha=data_sha256(basis),
                          head_prompts=heads, context=context.tolist(), context_sha=data_sha256(context),
                          params=dict(head=prev.HEAD_GAIN, contact=prev.CONTACT_GAIN,
                                      cycle=prev.MIN_CYCLE, key=prev.MIN_KEY, lag=prior.MAX_LAG,
                                      energy=prior.MIN_ENERGY, drive=MIN_DRIVE, degree=4),
                          cases=[dict(**asdict(c), **meta[c.key]) for c in cases])
        for stage in protocol.ROLL:
            selected = cases
            memory = banks[stage]
            if memory is not None:
                core.operator_memory = memory
            learned = native.digest(core)
            legacy.write_line(out, kind="freeze", stage=stage, state=learned,
                              memory=memory, memory_sha=data_sha256(memory))
            print(stage, "induced", len(selected), flush=True)
            with native.ExternalEvaluationBackupCache() as cache:
                for index, c in enumerate(selected, 1):
                    raw = native.free(core, c, ids, cache, query_mode="induced", record_cue=True,
                                      max_tokens=legacy.MAX_TOKENS, **legacy.POLICY)
                    ticks += raw["physical_ticks"]
                    legacy.write_line(out, kind="free", stage=stage, row=raw)
                    if index % 12 == 0:
                        print(stage, index, "ticks", ticks, flush=True)
                    if ticks > prior.MAX_TICKS or time.monotonic()-started > prior.MAX_SECONDS:
                        raise TimeoutError("Diagnostic budget exhausted")
            after = native.digest(core)
            native.check_vocab(core, ids)
            if after != learned or data_sha256(loop.w_projector) != w_sha:
                raise RuntimeError("State drift")
            if memory is not None:
                del core.operator_memory
            if native.digest(core) != fixed:
                raise RuntimeError("Training changed unrelated state")
            legacy.write_line(out, kind="restore", stage=stage, ticks=ticks, state=after,
                              cleared=fixed, projector=data_sha256(loop.w_projector))
    finally:
        loop.w_projector.copy_(anchor)
        del core.multiscale_basis, core.reciprocal_context
        if hasattr(core, "operator_memory"):
            del core.operator_memory
    restored = native.digest(core)
    if restored != initial or protocol.source() != files:
        raise RuntimeError("Rollback failed or source changed")
    legacy.write_line(out, kind="end", ticks=ticks, restored=restored, release_permitted=False,
                      swr_skipped_reason="read_only_free_generation_no_sleep_requested")


def main(protocol=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=sorted(prior.PINS))
    args = parser.parse_args()
    assets = {k: legacy.sha(args.assets / "data/gpt2" / k) for k in native.LOCAL_ASSET_SHA}
    if assets != native.LOCAL_ASSET_SHA:
        raise ValueError("Wrong GPT-2 BPE assets")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    core = native.ZiwagoPureSynapticDialogueOrganismV14(
        root=args.assets, workers=1, cpu_threads=1, seed=args.seed, cortical_shape=legacy.SHAPE,
        speech_representation="coincidence", collect_telemetry=False)
    try:
        with (args.out / "trace.jsonl").open("x", encoding="utf-8") as out:
            run(core, args.seed, out, assets, protocol=protocol)
    finally:
        core.close()
    print("trace.jsonl", legacy.sha(args.out / "trace.jsonl"))


if __name__ == "__main__":
    main()
