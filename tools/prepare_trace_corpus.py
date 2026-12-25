#!/usr/bin/env python3
"""Compile local structured JSONL into a native-token TraceFirst v1 corpus.

Usage:
 python tools/prepare_trace_corpus.py --input events.jsonl --vocab vocab.json \
      --merges merges.txt --out new-corpus --tokenizer-sha256 EXPECTED_SHA

Rows declare source, license, annotation_source, family_id, scene_id,
text, query, response, and predicates (possibly empty, for language-only).
A native role is an object {"text":"Nora","start":0,"end":4}; missing
roles use null or are omitted. Source/role annotations are supervision.
Use --synthetic-scenes N instead of --input for explicit generated fixtures.
No network, training, credential access, or native state mutation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from ziwago.cognition.language.trace_corpus import compile_records,save_compiled


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for i,line in enumerate(f,1):
            try:
                # Duplicate JSON object names are ambiguous. Refuse them.
                def pairs(values):
                    d={}
                    for key,val in values:
                        if key in d:raise ValueError("Duplicate JSON key")
                        d[key]=val
                    return d
                yield json.loads(line,object_pairs_hook=pairs)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{i}: invalid JSON record") from exc


def synthetic_rows(scenes):
    """Tiny reproducible graph-derived fixtures, not a benchmark corpus."""
    if type(scenes) is not int or not 1<=scenes<=100_000:
        raise ValueError("Synthetic scenes must be within [1,100000]")
    for i in range(scenes):
        agent=f"Agent {2*i+1}";recipient=f"Person {2*i+2}";obj=f"parcel {i+1}"
        for variant,words in (
                ("active",f"{agent} handed {obj} to {recipient}."),
                ("inverse",f"{recipient} received {obj} from {agent}.")):
            action="handed" if variant=="active" else "received"
            values={"AGENT":agent,"ACTION":action,"RECIPIENT":recipient,"OBJECT":obj}
            spans={}
            for role,value in values.items():
                lo=words.index(value)
                spans[role]={"start":lo,"end":lo+len(value),"text":value}
            family=f"tracefirst-synthetic-v1:{i}"
            for role,query,response,foil in (
                    ("AGENT",f"Who gave the {obj}?",agent,recipient),
                    ("RECIPIENT",f"Who received the {obj}?",recipient,agent)):
                yield {"family_id":family,"scene_id":family,
                       "contrast_group":family,"source":"synthetic:tracefirst-fixture-v1",
                       "source_revision":"1","source_document_id":family,
                       "license":"lab-generated","annotation_source":"graph",
                       "text":words,"query":query,"response":response+".","foil":foil+".",
                       "query_role":role,"predicates":[{"frame":"transfer","roles":spans}],
                       "variant":variant,"confidence":1.}


def native_codec(vocab,merges,expected_sha):
    h=hashlib.sha256()
    h.update(vocab.read_bytes());h.update(b"\x00::MERGES::\x00");h.update(merges.read_bytes())
    if h.hexdigest()!=expected_sha:
        raise ValueError("Tokenizer assets differ from exact recipient digest")
    from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state,_GPT2_PAT,_bpe_encode_piece
    _init_bpe_worker(str(vocab),str(merges))
    table,ranks,cache=_worker_bpe_state()
    if len(table)!=50257 or set(table.values())!=set(range(50257)):
        raise ValueError("Expected complete 50,257-ID native GPT2 vocabulary")
    def encode(text):
        text=text.strip()
        return [tid for piece in _GPT2_PAT.findall(" "+text) for tid in _bpe_encode_piece(piece,table,ranks,cache)] if text else []
    return encode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input",type=Path,help="Local version-pinned JSONL")
    source.add_argument("--synthetic-scenes",type=int,help="Graph-derived fixture count")
    for flag in ("vocab","merges","out"):
        parser.add_argument("--"+flag,required=True,type=Path)
    parser.add_argument("--tokenizer-sha256",required=True)
    parser.add_argument("--split-seed",type=int,default=20261225)
    parser.add_argument("--dev-fraction",type=float,default=.1)
    parser.add_argument("--reserve-fraction",type=float,default=.1)
    parser.add_argument("--max-tokens",type=int,default=2048)
    parser.add_argument("--max-records",type=int,default=1_000_000)
    parser.add_argument("--near-duplicate-threshold",type=float)
    parser.add_argument("--max-near-pairs",type=int,default=2_000_000)
    args=parser.parse_args()
    codec=native_codec(args.vocab,args.merges,args.tokenizer_sha256)
    rows=read_jsonl(args.input) if args.input is not None else synthetic_rows(args.synthetic_scenes)
    corpus=compile_records(rows,codec,tokenizer_sha256=args.tokenizer_sha256,split_seed=args.split_seed,
                           dev_fraction=args.dev_fraction,reserve_fraction=args.reserve_fraction,
                           max_tokens=args.max_tokens,max_records=args.max_records,
                           near_duplicate_threshold=args.near_duplicate_threshold,max_near_pairs=args.max_near_pairs)
    save_compiled(corpus,args.out)
    print(json.dumps(corpus.manifest,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
