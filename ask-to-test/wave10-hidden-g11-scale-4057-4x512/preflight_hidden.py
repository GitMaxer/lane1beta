#!/usr/bin/env python3
"""Prospective exact source/BPE/teacher split validation without Flat owner."""
import argparse,collections,hashlib,json
from pathlib import Path
import run_hidden as rh
import source_hidden as sh
import panel_hidden as ph
from ziwago.app import tokenizer
def req(v,m):
    if not v:raise RuntimeError(m)
def run(repo,assets):
    rh.verify_donor();torch,*_=rh.g11.rn.ar.source(repo.resolve(),assets.resolve())
    S,rows,truth=ph.inventory()
    tokenizer._init_bpe_worker(str(assets/"data/gpt2/vocab.json"),str(assets/"data/gpt2/merges.txt"))
    vocab,merges,cache=tokenizer._worker_bpe_state()
    rev={i:t for t,i in vocab.items()}
    def encode(text):
        return [i for piece in tokenizer._GPT2_PAT.findall(" "+text.strip())for i in tokenizer._bpe_encode_piece(piece,vocab,merges,cache)]
    def pieces(ids):
        return [bytes(tokenizer._GPT2_BYTE_DECODER[c]for c in rev[i])for i in ids]
    frozen=[]
    for s,r in zip(S,rows):
        prompt_ids=encode(s.prompt);out=encode(r["response"]) if r["response"]else []
        req(not(set(prompt_ids)&set(ph.BADGE_IDS)),"hidden badge BPE leakage")
        req(not r["response"]or out==[ph.BADGE_IDS[ph.BADGES.index(r["response"])]]and b"".join(pieces(out))==b" "+r["response"].encode(),"single actual hidden response BPE")
        witness=sh.witness_from_pieces(s,prompt_ids,pieces(prompt_ids))
        req(witness["key"][2]in ph.NAMES or r["split"]=="negative","known/unknown key authority")
        frozen.append(dict(r,prompt_ids=prompt_ids,response_ids=out,raw_sha=s.digest,source_witness=witness))
    req(len({tuple(r["prompt_ids"])for r in frozen})==34,"distinct exact source BPE")
    groups={}
    for st in ph.STAGES:
        rs=[r for r in frozen if r["stratum"]==st]
        req(len(rs)==8 and collections.Counter(r["response"]for r in rs)=={label:2 for label in ph.BADGES},"balanced hidden targets")
        groups[st]=dict(pairs=sorted({tuple(r["pair"])for r in rs}),templates=sorted({r["variant"]for r in rs}),sources=sorted(r["key"]for r in rs))
        for r in rs:
            opposite=next(x for x in rs if x["group"]==r["group"] and x["orientation"]==r["orientation"]and x["role"]!=r["role"])
            req(r["response"]!=opposite["response"]and r["source_witness"]["key"]!=opposite["source_witness"]["key"],"opposing role source/hidden target contrast")
    req(groups["train"]["pairs"]==groups["grammar_only"]["pairs"] and groups["pair_only"]["pairs"]==groups["both"]["pairs"] and set(groups["train"]["pairs"]).isdisjoint(groups["both"]["pairs"]),"exact unordered pair-group split")
    req(groups["train"]["templates"]==groups["pair_only"]["templates"]==[0] and groups["grammar_only"]["templates"]==groups["both"]["templates"]==[1],"exact grammar split")
    req(len({k for g in groups.values()for k in g["sources"]})==32,"mutually disjoint source rows")
    schedules=[[r["key"]for r in ph.schedule(frozen,wave)]for wave in (1,2,3)]
    # Independently swap target mapping after source creation; source witness/key
    # bytes do not depend on truth, source adapter receives only Source object.
    reversed_truth={r["key"]:ph.BADGES[::-1][ph.BADGES.index(r["response"])]for r in rows if r["response"]}
    req(all(reversed_truth[k]!=truth[k]for k in truth),"counterbalanced label fixture")
    req(all(sh.witness_from_pieces(s,frozen[i]["prompt_ids"],pieces(frozen[i]["prompt_ids"]))==frozen[i]["source_witness"]for i,s in enumerate(S)),"exact source witness unaffected by label swap")
    return dict(seed=ph.SEED,source_inventory=frozen,groups=groups,schedules=schedules,owner_allocated=False,runtime=rh.g11.rn.ar.RUNTIME,
                pins={m.__name__:sha for m,sha in rh.g11.PINS.items()},torch=torch.__version__,cuda_available=torch.cuda.is_available(),all_hidden_badges_absent_raw_BPE=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=run(a.repo,a.assets)
    with a.out.open("x")as f:json.dump(res,f,sort_keys=True,indent=2,allow_nan=False)
if __name__=="__main__":main()
