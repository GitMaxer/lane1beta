"""Aggregate only complete independently audited matched owners."""
import argparse,json,hashlib,base64
from pathlib import Path
from itertools import combinations
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from interference import arr

MODES=("stable","leaf_only","q4","axis_reuse")
SEEDS=(3233,3251)
def req(v,m):
    if not v:raise RuntimeError(m)
def native_panel(p):
    rows={};A={};anchors={};writers=[];token=[];ca3=[];failures=[];cases={};pre_exact={}
    with open(p)as f:
        for l in f:
            r=json.loads(l);s=r["stage"]
            if s=="start":cases={x["key"]:x for x in r["cases"]}
            if s=="panel" and r["tag"]in("post-A","post-B"):
                k=r["key"];tag=r["tag"];rank=r["ranks"][0]if r["ranks"]else None
                if rank and rank["eventful"]:
                    feats=[arr(e["read"]).copy()for e in r["events"]if e["stage"]=="decoder_component"and e["pos"]==0]
                    exact=[x for x in feats if data_sha256(torch.from_numpy(x))==rank["feature_sha256"]]
                    req(len(exact)>=1 and exact[0].shape==(516,),"actual held native feature hash")
                    rows[tag,k]=(exact[0].astype(np.float64),rank["target_eos_margin"])
                if tag=="post-A":pre_exact[k]=r["exact"]
                if tag=="post-B" and not r["exact"]:
                    gap=None
                    if rank and rank["eventful"]:
                        v=np.frombuffer(base64.b64decode(rank["score_f32_b64"]),dtype=np.float32)
                        gap=float(v[rank["target"]])-float(v[rank["winner"]])
                    failures.append(dict(key=k,expected=cases[k]["response"],actual=r["actual"]["observed_output"],pre_exact=pre_exact[k],target_rank=rank["rank"]if rank else None,content_minus_winner=gap,content_minus_EOS=rank["target_eos_margin"]if rank else None,learned_EOS=r["actual"]["learned_eos"]))
                if tag=="post-A" and int(k.split("-")[1])<2:
                    A[k]={field:r[field] for field in ("actual","ranks","receipts","events","exact","sidecar_after")}
            elif s=="wave_anchor" and r["wave"]<=3:anchors[r["wave"]]={k:r[k]for k in ("bank","sidecar","fact_counts","index_counts")}
            elif s=="writer" and len(writers)<120:writers.append(r)
            elif s=="relation_token_result" and len(token)<120:token.append(r)
            elif s=="ca3_write" and len(ca3)<60:ca3.append(r)
    def cos(x,y):
        return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
    before=[];after=[];drift=[];margin=[]
    for i in range(5):
        for c,d in combinations(range(4),2):
            ks=[f"held-{j}-{i}-giver"for j in (c,d)]
            if c<2 and d<2 and all(("post-A",k)in rows for k in ks):before.append(cos(*[rows["post-A",k][0]for k in ks]))
            if all(("post-B",k)in rows for k in ks):after.append(cos(*[rows["post-B",k][0]for k in ks]))
        for c in range(2):
            k=f"held-{c}-{i}-giver"
            if all((t,k)in rows for t in ("post-A","post-B")):
                x,y=rows["post-A",k],rows["post-B",k];drift.append(cos(x[0],y[0]))
                if x[1]is not None and y[1]is not None:margin.append(y[1]-x[1])
    mean=lambda x:float(np.mean(x))if x else None
    return dict(A_read_pair_count=len(before),A_read_cosine=mean(before),B_four_context_pair_count=len(after),B_four_context_cosine=mean(after),A_before_after_count=len(drift),A_before_after_cosine=mean(drift),A_held_content_margin_change=mean(margin),final_failures=failures),(A,anchors,writers,token,ca3)

def main():
    p=argparse.ArgumentParser();p.add_argument("evidence",type=Path);p.add_argument("raw_root",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    idx={}
    for path in a.evidence.glob("*.audit.json"):
        r=json.loads(path.read_text());req(r["status"]=="INDEPENDENT_Y22_SEQUENTIAL_AUDIT_PASS","all independent audits")
        idx[r["seed"],r["regime"]]=r
    req(set(idx)=={(s,m)for s in SEEDS for m in MODES},"exact prespecified 8-owner inventory")
    for s in SEEDS:req(len({idx[s,m]["initial_anchor"]for m in MODES})==1,"pristine matched anchors")
    arms={};parity={}
    for m in MODES:
        rr=[idx[s,m]for s in SEEDS];per={};diagnostics={}
        for s in SEEDS:
            raw=list(a.raw_root.glob(f"y22-run*/{s}-{m}.jsonl"));req(len(raw)==1,"one actual raw file")
            diag,info=native_panel(raw[0]);parity[s,m]=info if m in ("q4","axis_reuse")else None
            inter=json.loads((a.evidence/f"{s}-{m}.interference.json").read_text())
            per[str(s)]=dict(idx[s,m]["panels"],physical_rows=idx[s,m]["geometry"]["rows"],actual_read_geometry=diag,frozen_A_B_update_interference={k:v for k,v in inter.items()if k!="by_source"})
        arms[m]=dict(totals={k:sum(r["panels"][k]for r in rr)for k in rr[0]["panels"]},per_seed=per,final_unique=sum(r["geometry"]["stats"]["final_unique"]for r in rr),final_ambiguous=sum(r["geometry"]["stats"]["final_ambiguous"]for r in rr),actual_global_trace_ambiguous=sum(r["geometry"]["stats"].get("trace_ambiguous",0)for r in rr),max_abs_axis_offdiag=max(r["geometry"]["axis_max_offdiag"]for r in rr))
    for s in SEEDS:
        x,y=parity[s,"q4"],parity[s,"axis_reuse"];req(x==y,"exact A physical output/read/score/native credit/CA3 parity between geometry controls")
    rows=list(idx.values())
    result=dict(seed_count=2,matched_owner_count=8,train_ticks=sum(r["train_ticks"]for r in rows),eval_ticks=sum(r["eval_ticks"]for r in rows),captures=sum(r["captured_events"]for r in rows),score_vectors=sum(r["score_vectors"]for r in rows),typed_arrays=sum(r["typed_arrays"]for r in rows),raw_bytes=sum(r["raw_bytes"]for r in rows),revocation_denials=sum(r["geometry"]["stats"]["revoked_denials"]for r in rows),sibling_parity=sum(r["geometry"]["stats"]["sibling_parity"]for r in rows),Q4_reuse_A_physical_parity=True,arms=arms,release_permitted=False)
    with a.out.open("x")as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps({m:r["totals"]for m,r in arms.items()},indent=2))
if __name__=="__main__":main()
