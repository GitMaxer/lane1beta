"""Exhaust shared worlds on frozen panels, then perturb agreement and retained memory."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import active_ab, audit_dependence as audit
from tools.probes.audit_successor import require
from tools.probes.stream_order import Reader
from ziwago.app.tokenizer import _init_bpe_worker
from ziwago.cognition.language import dependence as model
from ziwago.cognition.language.operator_memory import recognize
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256


def compile_panel(directory, assets):
    raw = (directory/"trace.jsonl").read_bytes()
    cfg = json.loads(raw.splitlines()[0])
    seed = cfg["seed"]
    for k, v in cfg["assets"].items():
        require(sha256((assets/"data/gpt2"/k).read_bytes()).hexdigest() == v, "Wrong tokenizer")
    paths = [str(assets/"data/gpt2"/name) for name in ("vocab.json", "merges.txt")]
    _init_bpe_worker(*paths)
    for name, value in audit.audit(directory).items():
        require((directory/name).read_bytes() == value.encode(), "Evidence drift")
    reader = Reader(CompositionalVSABPEEncoder(*paths, seed=seed), cfg)
    trial = json.loads((directory/"learning.jsonl").read_bytes().splitlines()[0])
    _, units, pairs = next(audit.prev.data.corpus(seed))
    receipt = Flat.observe_dependence_stream(reader, " ".join(units), final=True,
                                            sources=audit.SOURCES, witness="sensor", seed=seed)
    require(receipt["events"] == trial["events"], "Full text vs chunk drift")
    panel = replace(vars(reader).pop("external_operator_stream"), pending=None)
    views = [tuple(bool(p.yes & (1 << w)) for p in panel.probes)
             for w in range(len(panel.space.pool))]
    require(len(set(views)) == len(views) == 924 and len(panel.probes) == 12, "Unexpected world")
    truth = tuple(active_ab.answer(units, pairs, vars(p)) for p in panel.probes)
    return reader, panel, views, views.index(truth), cfg


def run(reader, panel, channels, *, grouped, witness=True, keep=False):
    """Reuse only sensory compilation. No respondent data is passed ahead of its turn."""
    state = replace(panel, grouped=grouped, witness="sensor" if witness else None,
                    memory=getattr(reader, "operator_memory", None))
    result = model._advance(reader, state)
    while q := result["question"]:
        report = channels[q["source"]][q["index"]]
        result = Flat.answer_dependence(reader, q, q["source"], report)
    require(not hasattr(reader, "external_operator_stream"), "Unfinished panel")
    b, = result["batches"]
    if not keep:
        memory = vars(reader).pop("operator_memory", None)
        if b["deferred"]:
            require(memory is None, "Unexpected write")
        else:
            winner = panel.space.pool[b["ranking"]["winner"]]
            weights = {tuple(k): w for k, n, w in memory["rows"] if n == 4}
            require(tuple(weights.get(k) for k in panel.space.keys) == winner, "Weight drift")
    return b


def compare(reader, panel, channels, truth):
    a, b = [run(reader, panel, channels, grouped=flag) for flag in (False, True)]
    require(a["history"] == b["history"] and a["pairs"] == b["pairs"], "Different evidence")
    def outcome(result):
        if result["deferred"]:
            return "defer"
        return "right" if result["ranking"]["winner"] == truth else "wrong"
    links = [e["left"]+e["right"] for e in b["pairs"] if e["linked"]]
    witness = [t["question"]["index"] for t in b["history"] if t["question"]["action"] == "observe"]
    require(len(witness) == 3 and len(b["history"]) == 39, "Check count drift")
    return outcome(a), outcome(b), links, witness, b["remaining_after_checks"]


def retention(reader, panel, views, target, seed):
    data = (audit.prior.REPORT/f"seed{seed}"/"learning.jsonl").read_bytes()
    require(sha256(data).hexdigest() == audit.LEARNING[seed], "Prior table drift")
    reader.operator_memory = next(t["memory"] for t in map(json.loads, data.splitlines())
                                  if t["stage"] == "collude/B")
    truth = views[target]
    channels = {s: tuple(not v for v in truth) for s in panel.sources}
    channels["sensor"] = truth
    steps = []
    for step in range(6):
        writes = 0
        if step:
            b = run(reader, panel, channels, grouped=True, witness=step > 1, keep=True)
            writes = len(b["writes"])
        counts = Counter(right=0, wrong=0, unknown=0)
        for key, sign in zip(panel.space.keys, panel.space.pool[target], strict=True):
            effects, _ = recognize(reader.operator_memory, list(key))
            counts["unknown" if not effects else "right" if effects[len(key)-1] == sign else "wrong"] += 1
        steps.append(dict(step=step, **counts, writes=writes, memory_sha=data_sha256(reader.operator_memory)))
    require(steps[0]["memory_sha"] == steps[1]["memory_sha"], "Unobserved panel changed memory")
    del reader.operator_memory
    return steps


def evaluate(directory, assets):
    reader, panel, views, target, cfg = compile_panel(directory, assets)
    seed, truth = cfg["seed"], views[target]
    totals = defaultdict(Counter)
    rows = []
    for group in ("pair", "all"):
        for i, forged in enumerate(views):
            d = sum(x != y for x, y in zip(truth, forged, strict=True))
            channels = dict(a=forged, b=forged, c=truth if group == "pair" else forged, sensor=truth)
            a, b, links, witness, n = compare(reader, panel, channels, target)
            key = f"{group}/{d}"
            totals[key].update(worlds=1, flagged=int(bool(links)))
            totals[key]["I_"+a] += 1
            totals[key]["B_"+b] += 1
            rows.append([group, i, d, *witness, n, "|".join(links), a, b])
        print(seed, group, len(views), "worlds", flush=True)

    # Same per-source error probability. Only the coupling of a and b changes.
    noise, noise_stats = [], defaultdict(Counter)
    for draw in range(128):
        rng = random.Random(10000*seed+draw)
        hidden = rng.randrange(len(views))
        true = views[hidden]
        x, y = [tuple(t != (rng.random() < .25) for t in true) for _ in range(2)]
        for label, second in (("iid", y), ("copied", x)):
            channels = dict(a=x, b=second, c=true, sensor=true)
            a, b, links, witness, n = compare(reader, panel, channels, hidden)
            mistakes = sum(t != v for t, v in zip(true, x, strict=True))
            noise_stats[label].update(draws=1, flagged=int(bool(links)), same=int(x == second),
                                      errors=int(mistakes > 0), multiple=int(mistakes >= 2))
            noise_stats[label]["I_"+a] += 1
            noise_stats[label]["B_"+b] += 1
            encode = lambda v: "".join(str(int(bit)) for bit in v)
            noise.append([label, draw, hidden, encode(true), encode(x), encode(second),
                          *witness, n, "|".join(links), a, b])
    table = audit.prev.ep.table
    files = {"worlds.csv": table("coalition world distance check1 check2 check3 remaining links I B", rows),
             "noise.csv": table("condition draw world truth a b check1 check2 check3 remaining links I B", noise)}
    summary = dict(seed=seed, truth=target, results=dict(totals), noise=dict(noise_stats),
                   retention=retention(reader, panel, views, target, seed),
                   source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   files={k: sha256(v.encode()).hexdigest() for k, v in files.items()},
                   learning_sha256=cfg["learning_sha"])
    files["sweep.json"] = json.dumps(summary, indent=2, allow_nan=False, sort_keys=True)+"\n"
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("directories", type=Path, nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for d in args.directories or [audit.REPORT/f"seed{s}" for s in audit.PINS]:
        for name, value in evaluate(d, args.assets).items():
            if args.write:
                with (d/name).open("x", encoding="utf-8", newline="") as file:
                    file.write(value)
            else:
                require((d/name).read_bytes() == value.encode(), f"Sweep drift {name}")


if __name__ == "__main__":
    main()
