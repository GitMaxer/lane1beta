"""Stress temporal pairing in isolation. No cortex or free decoding here."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes.audit_stream import REPORT, align, audit, require
from ziwago.app.tokenizer import _init_bpe_worker
from ziwago.cognition.language.operator_memory import recognize
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


class Reader:
    """Use Flat's tokenizer, encoder and actual streaming update on a fresh table."""
    CONTENT_STOP = Flat.CONTENT_STOP
    encode_text, decode_token = Flat.encode_text, Flat.decode_token
    decode_tokens = Flat.decode_tokens
    clause_content_ids = Flat.clause_content_ids
    observe_operator_stream = Flat.observe_operator_stream
    learning_enabled = online_learning_enabled = external_online_learning_allowed = True

    def __init__(self, encoder, cfg):
        self.vsa_encoder = encoder
        self._id_to_token_raw = encoder.id_to_token
        self.multiscale_basis = torch.tensor(cfg["basis"], dtype=torch.float64)
        self.reciprocal_context = torch.tensor(cfg["context"], dtype=torch.float64)


def orders(n, seed):
    indexes = list(range(1,n+1))
    yield "original", indexes
    rng = random.Random(seed+2000)
    offsets = {i:rng.uniform(-1,1) for i in indexes}
    for size in (3,8):
        yield f"jitter_{size}", sorted(indexes, key=lambda i:i+size*offsets[i])
    yield "random", rng.sample(indexes,n)


def evaluate(directory, assets):
    raw = (directory/"trace.jsonl").read_bytes()
    cfg,*events = [json.loads(line) for line in raw.splitlines()]
    seed = cfg["seed"]
    for name,value in audit(directory).items():
        require((directory/name).read_bytes() == value.encode(), "Evidence changed")
    chunks = [e for e in events if e["kind"] == "chunk" and e["stage"] == "B"]
    frozen = next(e["memory"] for e in events if e["kind"] == "freeze" and e["stage"] == "B")
    units,_,links,_ = align(chunks,seed,"B")
    expected = {claim:(fact,score > 0) for _,claim,fact,*_,score in links}
    paths = [assets/"data/gpt2"/f for f in ("vocab.json","merges.txt")]
    for p in paths:
        require(sha256(p.read_bytes()).hexdigest() == cfg["assets"][p.name], "Wrong BPE asset")
    _init_bpe_worker(*map(str,paths))
    encoder = CompositionalVSABPEEncoder(*map(str,paths), seed=seed)
    runs = []
    for order, indexes in orders(len(units), seed):
        text = " ".join(units[i-1] for i in indexes)
        for delay in (1,4,8):
            reader = Reader(encoder,cfg)
            # One chunk instead of the native run's arbitrary character cuts.
            rows = reader.observe_operator_stream(text, final=True, max_delay=delay)["events"]
            require(len(rows) == len(indexes), "Lost utterance")
            table = getattr(reader,"operator_memory",None)
            if order == "original" and delay == 8:
                require(frozen == table and rows == [r for c in chunks for r in c["receipt"]["events"]],
                        "Chunk-dependent learning")
            edges = []
            for row in rows:
                if row["status"] != "updated":
                    continue
                now, earlier = indexes[row["at"]-1], indexes[row["previous"]-1]
                a,b = (now,earlier) if row["fact_first"] else (earlier,now)
                true_fact,positive = expected.get(a,(None,None))
                edges.append(dict(claim=a, fact=b, matched=b==true_fact,
                                  wrong_sign=None if positive is None else
                                  positive != (row["agreement"] > 0)))
            target = reader.encode_text("by no means")
            _,matches = recognize(table,target)
            learned = any(m["ids"] == target and m["weight"] < 0 for m in matches)
            runs.append(dict(order=order, delay=delay, input_order=indexes, edges=edges,
                             correct=sum(e["matched"] for e in edges), accepted=len(edges),
                             wrong_sign=sum(e["wrong_sign"] is True for e in edges),
                             unscored=sum(e["wrong_sign"] is None for e in edges), learned=learned))
    return dict(seed=seed, source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                trace_sha256=sha256(raw).hexdigest(), expected=len(expected), results=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("directories", type=Path, nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for d in args.directories or [REPORT/"seed71", REPORT/"seed83"]:
        report = evaluate(d,args.assets)
        data = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)+"\n"
        if args.write:
            with (d/"order.json").open("x", encoding="utf-8", newline="") as out:
                out.write(data)
        else:
            require((d/"order.json").read_bytes() == data.encode(), "Order replay drift")
        for r in report["results"]:
            print(report["seed"], *(r[k] for k in ("order","delay","correct","accepted",
                                                   "wrong_sign","unscored","learned")))


if __name__ == "__main__":
    main()
