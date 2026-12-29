"""03.3.1 controlled sparse event intervention on read-only Flat owners."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from tools.probes.frontier_geometry_native import (
    Flat, ExternalEvaluationBackupCache, capture, case, hook, vector, require,
    train_cases, pair, train_wave, pair_rows, STAGES)
from tools.probes.frontier_geometry_contract import distance
from tools.probes.frontier_sparse_events import ARMS, GROUPS, PANEL, PAIRS, intervene, parity
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, digest, check_vocab, source_identity, verify_source_identity, free)

SEEDS = (1885, 1886)
PIN = '7a30b5f6a17fd754ae465d53cf2972f32e7eccf7'


def emit(stage, **fields):
    print("FRONTIER0331 " + json.dumps(dict(stage=stage, **fields),
                                      sort_keys=True, allow_nan=False), flush=True)


@contextmanager
def transport(core, prompt, arm):
    """Late, prompt-only transport. No teacher ID, answer, logit, or tick."""
    original = core._decoder_query
    rec = {}

    def encode(text):
        return tuple(vector(core.get_vec64(t)) for t in core.encode_text(text))

    def pool(q, poles):
        require(not rec, "duplicate native aggregation")
        base = original(q, poles)
        tick = int(core.chemistry.tick)
        result, info = intervene(vector(base), prompt, arm, encode)
        out = base.new_tensor(result.vector) if result.applied else base
        require(int(core.chemistry.tick) == tick, "intervention advanced physical clock")
        require(math.isclose(float(out.norm()), float(base.norm()), rel_tol=1e-6,
                             abs_tol=1e-8), "residual changed query magnitude")
        rec.update(before=vector(base), chosen=vector(out), poles=tuple(map(vector, poles)),
                   route=info, residual=result.residual_norm, applied=result.applied)
        return out

    with hook(core, '_decoder_query', pool):
        yield rec
    require('chosen' in rec, 'native query was not observed')


def controls(core, lessons, ids, phase, arm):
    origin = digest(core)
    hits = set()
    with ExternalEvaluationBackupCache() as cache:
        for c in lessons:
            with transport(core, c.prompt, arm) as t:
                raw = free(core, c, ids, cache, recovery=1, release=True, max_tokens=3)
            require(not t["applied"] and digest(core) == origin, "A no-op/restore")
            if raw["exact_eos"]:
                hits.add(c.key)
            emit("A", key=c.key, phase=phase, arm=arm, output=core.decode_tokens(raw["decision_ids"]),
                 decisions=raw["decision_ids"], exact=raw["exact_eos"], ticks=raw["physical_ticks"],
                 eventless=raw["eventless_decisions"], restore=True, applied=t["applied"])
    return hits


def probe(core, c, ids, cache, arm):
    with transport(core, c.prompt, arm) as t:
        row = capture(core, c, ids, cache, "native")
    require(t["chosen"] == row["layers"]["decoder_query"], "observed query disagrees")
    return row, t


def offline(records, arm):
    """Factorial parity control on real first-decision codes, after generation."""
    for subset in itertools.combinations(GROUPS, 3):
        for layer in ("raw_prompt", "prepared_query", "decoder_query", "l5", "decoder_read"):
            def book(view):
                out = {}
                for role, group in zip("uvw", subset):
                    for i in (0, 1):
                        v = records[f"{group}.{view}.{i}"]["layers"][layer]
                        out[role+str(i)] = v if v and math.hypot(*v) > 1e-12 else None
                return out
            ref = book("base")
            for view in ("base", "para", "swap"):
                result = parity(ref, book(view))
                require(sum(result.values()) == 24, "missing parity observations")
                emit("parity", arm=arm, axes=subset, layer=layer, view=view, counts=result)


def evaluate(core, cases, ids, arm, stock):
    origin = digest(core)
    records, receipts = {}, {}
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            r, t = probe(core, c, ids, cache, arm)
            records[c.key], receipts[c.key] = r, t
            delta = None
            if stock:
                s, st = stock[0][c.key], stock[1][c.key]
                require(t["poles"] == st["poles"] and t["before"] == st["before"]
                        and r["meta"]["ca3_pole_indices"] == s["meta"]["ca3_pole_indices"]
                        and r["token_ids"] == s["token_ids"]
                        and all(r["layers"][k] == s["layers"][k] for k in STAGES[:3]),
                        "upstream state mismatch")
                if not t["applied"]:
                    require(r == s, "no-op output mismatch")
                delta = {k: asdict(distance(s["layers"][k], r["layers"][k]))
                         for k in STAGES[3:]}
            emit("case", key=c.key, arm=arm, prompt=c.prompt, target=c.target, output=r["output"],
                 decisions=r["decision_ids"], exact=r["exact_eos"], eventful=r["meta"]["eventful"],
                 frames=r["first_physical_frames"], ticks=r["physical_ticks"],
                 eventless=r["eventless_decisions"], rank=r["first_rank"],
                 ca3=r["meta"]["ca3_pole_indices"], poles=len(t["poles"]),
                 route=t["route"], residual=t["residual"], applied=t["applied"],
                 stock_delta=delta)
        for c in (cases[0], cases[7]):
            require(probe(core, c, ids, cache, arm) == (records[c.key], receipts[c.key]),
                    "repeat mismatch")
            emit("repeat", arm=arm, key=c.key, exact=True)
    require(digest(core) == origin, "owner mismatch")
    comparisons, _ = pair_rows(core, records, PAIRS, ())
    for p in comparisons:
        emit("pair", arm=arm, **p)
    offline(records, arm)
    emit("panel", arm=arm, exact=sum(r["exact_eos"] for r in records.values()),
         events=sum(r["meta"]["eventful"] for r in records.values()),
         total=len(records), restored=True)
    return records, receipts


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
         shape=[4, 256], cases=len(PANEL), pairs=len(PAIRS))
    core = Flat(root=root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(4, 256),
                speech_representation="coincidence", collect_telemetry=False)
    try:
        ids = list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core, ids)
        cases = [case(core, *v) for v in PANEL]
        require(len({tuple(core.encode_text(c.prompt)) for c in cases}) == len(cases),
                "duplicate tokenized probes")
        lessons = train_cases(core)
        before = controls(core, lessons, ids, "fresh", "stock")
        train = [c for c in lessons if c.split == "train"]
        for wave in range(1, 4):
            schedule = []
            for rep in range(3):
                for j in range(2):
                    two = train[2*j:2*j+2]
                    schedule.extend(two[::-1] if ((wave-1)*3+rep+j)%2 else two)
            tick = int(core.chemistry.tick)
            r = train_wave(core, [pair(core, c) for c in schedule], wave)
            emit("train", wave=wave, presentations=len(schedule), ticks=int(core.chemistry.tick)-tick,
                 mesh=r["spiking_token_updates"], dendritic=r["readout_token_updates"])
        owner = digest(core)
        after = controls(core, lessons, ids, "post", "stock")
        qualified = len(after) == 8 and any("heldout" in k for k in after - before)
        emit("acquisition", fresh=len(before), post=len(after), qualified=qualified)
        stock = None
        for arm in ARMS:
            result = evaluate(core, cases, ids, arm, stock)
            if arm == "stock":
                stock = result
            require(digest(core) == owner, "paired evaluation changed owner")
        retained = controls(core, lessons, ids, "post", "bound")
        require(after == retained and digest(core) == owner, "A control regression")
        check_vocab(core, ids)
        verify_source_identity(identity, source_identity())
        emit("end", seed=seed, qualified=qualified, retained=len(retained), restored=True,
             installed=False, total=len(PANEL)*len(ARMS), comparisons=len(PAIRS)*len(ARMS))
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = cli.parse_args()
    run(args.assets, args.seed)
