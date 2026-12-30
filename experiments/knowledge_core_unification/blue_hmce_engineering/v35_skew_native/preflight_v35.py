#!/usr/bin/env python3
"""Prospective one-map native source/BPE component validation (M1 not executed), no Flat owner."""
import argparse,collections,hashlib,json
from pathlib import Path
import run_v35 as rv
import source_hidden as sh
import panel_v35 as ph
from ziwago.app import tokenizer
def req(v,m):
    if not v:raise RuntimeError(m)
def run(repo,assets):
    rv.verify_donor();torch,*_=rv.g11.rn.ar.source(repo.resolve(),assets.resolve())
    tokenizer._init_bpe_worker(str(assets/"data/gpt2/vocab.json"),str(assets/"data/gpt2/merges.txt"))
    vocab,merges,cache=tokenizer._worker_bpe_state();rev={i:t for t,i in vocab.items()}
    def encode(text):return [i for piece in tokenizer._GPT2_PAT.findall(" "+text.strip())for i in tokenizer._bpe_encode_piece(piece,vocab,merges,cache)]
    def pieces(ids):return [bytes(tokenizer._GPT2_BYTE_DECODER[c]for c in rev[i])for i in ids]
    frozen={};schedules={};groups={};source_sets={}
    for mapping in ph.MAPS:
        S,rows=ph.inventory(mapping);source_sets[mapping]=S;pack=[]
        for s,r in zip(S,rows):
            prompt_ids=encode(s.prompt);out=encode(r["response"])if r["response"]else[]
            req(not(set(prompt_ids)&set(ph.LABEL_IDS)),"hidden role target BPE in source")
            req(not r["response"]or out==[ph.LABEL_IDS[ph.LABELS.index(r["response"])]]and b"".join(pieces(out))==b" "+r["response"].encode(),"actual singleton hidden BPE")
            w=sh.witness_from_pieces(s,prompt_ids,pieces(prompt_ids))
            req(w["key"]==["observed_badge_role",r["role"],r["reference"]],"actual source-only role/ref identity")
            pack.append(dict(r,prompt_ids=prompt_ids,response_ids=out,raw_sha=s.digest,source_witness=w))
        req(len({tuple(r["prompt_ids"])for r in pack})==34,"distinct exact prompt BPE")
        frozen[mapping]=pack
        groups[mapping]={}
        for st in ph.STAGES:
            rr=[r for r in pack if r["stratum"]==st]
            req(len(rr)==8 and collections.Counter(r["response"]for r in rr)=={label:2 for label in ph.LABELS},"balanced hidden labels")
            req(len({(r["reference"],r["role"])for r in rr})==8,"eight exact observed literal role/ref keys")
            groups[mapping][st]=dict(pairs=sorted({tuple(r["pair"])for r in rr}),templates=sorted({r["variant"]for r in rr}),sources=sorted(r["key"]for r in rr))
        z=groups[mapping]
        req(z["train"]["pairs"]==z["grammar_only"]["pairs"] and z["pair_only"]["pairs"]==z["both"]["pairs"]and set(z["train"]["pairs"]).isdisjoint(z["both"]["pairs"]),"exact unordered source groups")
        req(z["train"]["templates"]==z["pair_only"]["templates"]==[0]and z["grammar_only"]["templates"]==z["both"]["templates"]==[1],"held exact grammar")
        schedules[mapping]=[[r["key"]for r in ph.schedule(pack,w)]for w in (1,2,3)]
    req(source_sets["M0"]==source_sets["M1"]and groups["M0"]==groups["M1"]and schedules["M0"]==schedules["M1"],"same exact source geometry/schedule across mirror maps")
    for x,y in zip(frozen["M0"],frozen["M1"]):
        req(x["raw_sha"]==y["raw_sha"] and x["prompt_ids"]==y["prompt_ids"]and x["source_witness"]==y["source_witness"],"exact same source witness across mirror label maps")
        if x["response"]is not None:req(x["response"]!=y["response"],"every query target changes in mirrored teacher map")
    for name in ph.NAMES:
        for st in ph.STAGES:
            k={(mapping,r["role"]):r["response"]for mapping in ph.MAPS for r in frozen[mapping]if r["stratum"]==st and r["reference"]==name}
            req(k["M0","sender"]!=k["M0","recipient"]and k["M0","sender"]==k["M1","recipient"]and k["M0","recipient"]==k["M1","sender"],"two distinct hidden facts and exact mirroring")
    return dict(seed=ph.SEED,source_inventory_by_mapping=frozen,groups_by_mapping=groups,schedules_by_mapping=schedules,
                owner_allocated=False,runtime=rv.g11.rn.ar.RUNTIME,pins={m.__name__:sha for m,sha in rv.g11.PINS.items()},
                torch=torch.__version__,cuda_available=torch.cuda.is_available(),all_hidden_badges_absent_raw_BPE=True,mirror_source_and_schedule_exact=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=run(a.repo,a.assets)
    with a.out.open("x")as f:json.dump(res,f,sort_keys=True,indent=2,allow_nan=False)
if __name__=="__main__":main()
