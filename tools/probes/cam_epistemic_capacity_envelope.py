"""Detached TRAIN-only class-family feasibility envelopes; never install W.

Reuse exact native first/conditional rows, all naturally known terminal
protections. No held inputs, no changes to fixed radius/margin. Each subset
is a diagnostic necessary condition for full fit, NOT a promoted policy.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import torch
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy,solve

SUBSETS={
    "known_only":frozenset(("known",)),
    "known_halt":frozenset(("known","halt")),
    "known_retry":frozenset(("known","retry")),
    "halt_retry":frozenset(("halt","retry")),
    "all_first":frozenset(("known","halt","retry")),
    "all_with_terminal":frozenset(("known","halt","retry","terminal_halt","terminal_retry")),
}

def run(raw):
    out=[]
    for f in raw["fixtures"]:
        for mode,a in f["arms"].items():
            if a["update"] is None:continue
            fit={(r["key"],r["world"]):r for r in a["fit"]};vocab=a["fit"][0]["observed"][0]["vocab"]
            W=torch.tensor(f["start_projector"],dtype=torch.float32)
            x=[];y=[];classes=[]
            for j,world,pos in a["selected"]:
                r=fit[j,world];assert j in f["train_keys"]
                x.append(r["conditional"][pos]["feature"]);y.append(vocab.index(r["target"] if pos==0 else f["eos_id"]))
                kind="retry" if r["retry"] else "halt" if r["expected"] is None else "known"
                classes.append(("terminal_"+kind) if pos else kind)
            X=torch.tensor(x,dtype=torch.float32);Y=torch.tensor(y,dtype=torch.long)
            T=torch.tensor([fit[j,w]["conditional"][pos]["feature"] for j,w,pos in a["protected"]],dtype=torch.float32)
            receipts={}
            for name,subset in SUBSETS.items():
                ids=[i for i,k in enumerate(classes) if k in subset]
                if len(ids)<2:continue
                _,r=solve(W,X[ids],Y[ids],T,MaxMinPolicy(row_contract="diverse"))
                receipts[name]=dict(rows=len(ids),status=r["status"],upper=r["dual_upper"],lower=r["native_fp32_primal_lower"],gap=r["duality_gap"])
            # Exact numerical duplicate different-label observations are an
            # independent impossibility (positive full-vocab margins cannot
            # both hold), independent of trust-region size.
            duplicate=[]
            for i in range(len(X)):
                for j in range(i):
                    if Y[i]!=Y[j] and torch.equal(X[i],X[j]):
                        duplicate.append((j,i,classes[j],classes[i]))
            out.append(dict(seed=f["seed"],mode=mode,subsets=receipts,exact_conflicting_rows=duplicate))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=run(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="DETACHED_TRAIN_ONLY_EPISTEMIC_CAPACITY_NO_INSTALL",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["mode"],{k:round(v["upper"],4) for k,v in r["subsets"].items()},"exact collisions",len(r["exact_conflicting_rows"]))
if __name__=="__main__":main()
