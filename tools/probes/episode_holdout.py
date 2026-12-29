"""Additional temporal permutations on the two frozen scripts, without decoding."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.probes.audit_episode import REPORT, archive, audit, require, verify_plan
from tools.probes.episode_ab import collect
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.stream_order import Reader, orders
from ziwago.app.tokenizer import _init_bpe_worker
from ziwago.cognition.language.operator_memory import recognize
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


class TestStream(Reader):
    observe_episodic_stream = Flat.observe_episodic_stream


def retention(encoder, sensory, cfg, clean, original, seed):
    """Start each trial from the identical clean bank, then expose it to one shuffle."""
    bank = clean["memory"]

    def sign(memory, ids):
        _, matches = recognize(memory, ids)
        full = [m for m in matches if m["ids"] == ids]
        return (1 if full[0]["weight"] > 0 else -1) if full else 0

    keys = [ids for ids, _, _ in bank["rows"] if sign(bank, ids)]
    require(len(keys) == 12, "Unexpected clean operator set")
    expected = [sign(bank, k) for k in keys]
    runs = []
    for order_seed in (seed, *range(10000, 10016)):
        order = dict(orders(len(original), order_seed))["random"]
        units = [original[i-1] for i in order]
        for arm in "AB":
            reader = TestStream(encoder, cfg)
            reader.vsa_encoder = sensory
            reader.operator_memory = bank
            result = collect(reader, order_seed, "random", order, units, arm)
            predicted = [sign(result["memory"], key) for key in keys]
            runs.append(dict(order_seed=order_seed, arm=arm, memory_sha=result["memory_sha"],
                             unchanged=result["memory_sha"] == clean["memory_sha"],
                             signs=predicted, missing=predicted.count(0),
                             kept=sum(a == b for a,b in zip(predicted,expected,strict=True))))
            require(data_sha256(bank) == clean["memory_sha"], "Warm start mutated")
    return dict(initial_sha=clean["memory_sha"], keys=keys, expected=expected, runs=runs)


def study(directory, assets):
    cfg = json.loads((directory/"trace.jsonl").read_bytes().splitlines()[0])
    seed = cfg["seed"]
    for name,value in audit(directory).items():
        require((directory/name).read_bytes()==value.encode(),"Audit drift")
    _,original,truth,_,_ = archive(seed)
    learning = [json.loads(s) for s in (directory/"learning.jsonl").read_bytes().splitlines()]
    tagged = next(t for t in learning if t["stage"]=="place/B")
    locations = dict(zip(tagged["order"],tagged["units"],strict=True))
    paths = [assets/"data/gpt2"/f for f in ("vocab.json","merges.txt")]
    for path in paths:
        require(sha256(path.read_bytes()).hexdigest()==cfg["assets"][path.name], "Wrong BPE asset")
    _init_bpe_worker(*map(str,paths))
    encoder = CompositionalVSABPEEncoder(*map(str,paths),seed=seed)
    # All arms reuse the same immutable sensory projections.
    sensory = SimpleNamespace(project_token_to_cortex=lru_cache(256)(encoder.project_token_to_cortex))
    totals, buffer = {}, io.StringIO()
    writer = csv.writer(buffer,lineterminator="\n")
    writer.writerow(["order_seed","condition","arm","correct","accepted","wrong_sign",
                     "unscored","source_links"])
    for permutation in range(10000,10016):
        variants = dict(orders(len(original),permutation))
        for name in ("jitter_3","jitter_8","random","place"):
            order = variants.get(name,variants["random"])
            units = [locations[i] if name=="place" else original[i-1] for i in order]
            for arm in "AB":
                reader = TestStream(encoder,cfg)
                reader.vsa_encoder = sensory
                trial = collect(reader,permutation,name,order,units,arm)
                rows = {r["at"]:r for r in trial["events"]}
                if arm=="A":
                    links = [(i,r["previous"]) if r["fact_first"] else (r["previous"],i)
                             for i,r in rows.items() if r["status"]=="updated"]
                else:
                    links = [(a,b) for a,b,_ in verify_plan(trial,rows)]
                pairs = [(order[a-1],order[b-1]) for a,b in links]
                hits = sum(truth.get(a)==b for a,b in pairs)
                wrong = sum(a in truth and original[truth[a]-1]!=original[b-1] for a,b in pairs)
                unscored = sum(a not in truth for a,b in pairs)
                writer.writerow([permutation,name,arm,hits,len(links),wrong,unscored,
                                 json.dumps(pairs,separators=(",",":"))])
                totals.setdefault(name+"/"+arm, Counter()).update(
                    correct=hits, accepted=len(links), wrong_sign=wrong,
                    unscored=unscored, expected=len(truth))
    csv_text = buffer.getvalue()
    clean, clean_b = learning[:2]
    require(clean["memory"] == clean_b["memory"], "Unpaired retention baseline")
    warm = retention(encoder, sensory, cfg, clean, original, seed)
    report = dict(seed=seed, results=totals, retention=warm,
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  learning_sha256=cfg["learning_sha"],csv_sha256=sha256(csv_text.encode()).hexdigest())
    return {"holdout.csv":csv_text,"holdout.json":json.dumps(report,indent=2,sort_keys=True)+"\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",required=True,type=Path)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("directories",nargs="*",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for d in args.directories or [REPORT/"seed71",REPORT/"seed83"]:
        results = study(d,args.assets)
        for name,text in results.items():
            if args.write:
                with (d/name).open("x",encoding="utf-8",newline="") as out:
                    out.write(text)
            else:
                require((d/name).read_bytes()==text.encode(), "Holdout replay drift")
        print(d.name,json.loads(results["holdout.json"])["results"])


if __name__=="__main__":
    main()
