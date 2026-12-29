"""Further randomized, unsegmented transcripts. No cortex or free decoding."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes.audit_predictive import REPORT, audit, data, require, score
from tools.probes.predictive_ab import collect
from tools.probes.stream_order import Reader
from ziwago.app.tokenizer import _init_bpe_worker
from ziwago.cognition.language.operator_memory import recognize
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

SYMBOLS = ("loud", "fast", "low", "high", "old", "slow",
           "bright", "flat", "dark", "warm", "neat", "silent")


class Sensor(Reader):
    observe_episodic_stream = Flat.observe_episodic_stream
    observe_predictive_stream = Flat.observe_predictive_stream


def conditions(seed, draw):
    rng = random.Random(draw + 60000)
    for name, units, pairs in data.corpus(seed, draw=draw):
        if name == "old":
            # Keep all four old subjects. Change color incidence, not the signs.
            varied = units.copy()
            for a, b in pairs.items():
                if rng.getrandbits(1):
                    varied[a-1], varied[b-1] = data._flip(units[a-1]), data._flip(units[b-1])
            yield "varied", varied, pairs, {}
        if name in ("split", "more"):
            yield name, units, pairs, {}
        if name == "more":
            symbols = rng.sample(SYMBOLS, len(SYMBOLS))
            code = {k: (symbol, rng.choice((-1, 1)))
                    for k, symbol in zip(data.EXPRESSIONS, symbols, strict=True)}
            coded = units.copy()
            for a, b in pairs.items():
                statement = units[a-1]
                expr, = [k for k in code if f" {k} " in statement]
                symbol, sign = code[expr]
                coded[a-1] = statement.replace(f" {expr} ", f" {symbol} ")
                same = statement.split()[-1] == units[b-1].split()[-1]
                if same != (sign == 1):
                    coded[b-1] = data._flip(units[b-1])
            yield "coded", coded, pairs, dict(code.values())


def predictions(trial):
    if trial["stage"] == "B":
        batch, = trial["batches"]
        return batch
    guesses = [dict(claim=w["claim"], sign=1 if w["agreement"] > 0 else -1,
                    candidates=[w["fact"]]) for b in trial["batches"] for w in b["writes"]]
    return dict(predictions=guesses, survivors=None)


def study(directory, assets):
    for name, value in audit(directory).items():
        require((directory/name).read_bytes() == value.encode(), "Main audit drift")
    cfg = json.loads((directory/"trace.jsonl").read_bytes().splitlines()[0])
    seed = cfg["seed"]
    paths = [assets/"data/gpt2"/f for f in ("vocab.json", "merges.txt")]
    for path in paths:
        require(sha256(path.read_bytes()).hexdigest() == cfg["assets"][path.name], "Wrong BPE asset")
    _init_bpe_worker(*map(str, paths))
    encoder = CompositionalVSABPEEncoder(*map(str, paths), seed=seed)
    sensory = SimpleNamespace(project_token_to_cortex=lru_cache(256)(encoder.project_token_to_cortex))

    def observe(arm, units, draw):
        reader = Sensor(encoder, cfg)
        reader.vsa_encoder = sensory
        return dict(stage=arm, **collect(reader, arm, units, draw))

    # Order intervention. These are identical words in completely reversed order.
    checks = {}
    learned = (directory/"learning.jsonl").read_bytes()
    archived = {r["stage"]: r for r in map(json.loads, learned.splitlines())}
    for name, units, _ in data.corpus(seed):
        old = archived[name+"/B"]
        new = observe("B", units[::-1], seed+1)
        a, b = old["batches"][0], new["batches"][0]
        require(old["memory_sha"] == new["memory_sha"] and
                all(a[k] == b[k] for k in ("survivors", "keys", "positive", "status")),
                "Order-dependent consensus")
        reversed_index = lambda i: len(units)+1-i
        q = {reversed_index(g["claim"]): (g["sign"], sorted(map(reversed_index, g["candidates"])))
             for g in b["predictions"]}
        require(q == {g["claim"]: (g["sign"], g["candidates"]) for g in a["predictions"]},
                "Order-dependent candidates")
        checks[name] = new["memory_sha"]

    # Unlike the cold, independent comparisons above, keep one table here.
    reader = Sensor(encoder, cfg)
    reader.vsa_encoder = sensory
    retention = []
    for condition in ("more", "old", "repeat", "broken", "flip", "flip"):
        units = archived[condition+"/B"]["units"]
        feedback = reader.observe_predictive_stream(" ".join(units), final=True)
        batch, = feedback["batches"]
        state = reader.operator_memory
        signs = {}
        for phrase in data.EXPRESSIONS:
            ids = reader.encode_text(phrase)
            _, matches = recognize(state, ids)
            match = next((r for r in matches if r["ids"] == ids), None)
            signs[phrase] = (1 if match["weight"] > 0 else -1) if match else 0
        retention.append(dict(condition=condition, writes=len(batch["writes"]),
                              memory_sha=data_sha256(state), signs=signs, memory=state))
    require(retention[0]["memory_sha"] == checks["more"] and
            all(r["memory_sha"] == checks["more"] for r in retention[:4]), "Retention drift")
    require(all(v and retention[-1]["signs"][k] == -v for k, v in retention[0]["signs"].items()),
            "Failed to relearn reversed signs")

    totals, buffer = {}, io.StringIO()
    header = ["draw", "condition", "arm", "input_sha", "memory_sha", "survivors", "targets",
              "decided", "correct", "wrong", "unique", "exact", "covered", "original",
              "original_correct", "extra", "code_correct", "code_wrong", "code_signs", "guesses"]
    writer = csv.DictWriter(buffer, fieldnames=header, lineterminator="\n")
    writer.writeheader()
    keys = Sensor(encoder, cfg)
    start = 10000 if seed == 71 else 10016
    for draw in range(start, start+16):
        for condition, units, pairs, code in conditions(seed, draw):
            for arm in "AB":
                trial = observe(arm, units, draw)
                batch = predictions(trial)
                guesses = batch["predictions"]
                stats, _ = score(units, pairs, batch)
                stats["extra"] = sum(g["claim"] not in pairs for g in guesses)
                code_signs = {}
                for symbol, target in code.items():
                    ids = keys.encode_text(symbol)
                    _, matches = recognize(trial["memory"], ids)
                    match = next((r for r in matches if r["ids"] == ids), None)
                    sign = (1 if match["weight"] > 0 else -1) if match else 0
                    code_signs[symbol] = [target, sign]
                stats["code_correct"] = sum(x == y for x, y in code_signs.values())
                stats["code_wrong"] = sum(x == -y for x, y in code_signs.values())
                writer.writerow(dict(draw=draw, condition=condition, arm=arm,
                                     input_sha=sha256(" ".join(units).encode()).hexdigest(),
                                     memory_sha=trial["memory_sha"], survivors=batch["survivors"],
                                     code_signs=json.dumps(code_signs, sort_keys=True),
                                     guesses=json.dumps([[g["claim"], g["sign"], g["candidates"]]
                                                        for g in guesses], separators=(",", ":")),
                                     **stats))
                totals.setdefault(condition+"/"+arm, Counter()).update(
                    **stats, runs=1, resolved=int(batch["survivors"] == 1),
                    inconsistent=int(batch["survivors"] == 0))
    csv_text = buffer.getvalue()
    report = dict(seed=seed, results=totals, reverse=checks, retention=retention,
                  learning_sha256=cfg["learning_sha"],
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  csv_sha256=sha256(csv_text.encode()).hexdigest())
    return {"holdout.csv": csv_text, "holdout.json": json.dumps(report, indent=2, sort_keys=True)+"\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("directories", nargs="*", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for d in args.directories or [REPORT/"seed71", REPORT/"seed83"]:
        results = study(d, args.assets)
        for name, value in results.items():
            if args.write:
                with (d/name).open("x", encoding="utf-8", newline="") as out:
                    out.write(value)
            else:
                require((d/name).read_bytes() == value.encode(), "Holdout replay drift")
        print(d.name, json.loads(results["holdout.json"])["results"])


if __name__ == "__main__":
    main()
