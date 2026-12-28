"""Detached two-key nonanswer coreset capacity sweep, all known protected.

This is a numerical diagnostic, not licence to install a partially fit
projector. Enumerate every 2-key subset of correction training keys; retain
all original known first rows and all protected genuine known terminals.
Only actual measured train features enter, no held data or radius change.
"""
import argparse,gzip,hashlib,itertools,json
from pathlib import Path
import torch
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy,solve

def run(raw):
    out=[]
    for f in raw["fixtures"]:
        mode="epistemic_simplex" if "epistemic_simplex" in f["arms"] else "epistemic"
        a=f["arms"][mode]
        if a["update"] is None:continue
        fit={(r["key"],r["world"]):r for r in a["fit"]};vocab=a["fit"][0]["observed"][0]["vocab"]
        W=torch.tensor(f["start_projector"],dtype=torch.float32)
        T=torch.tensor([fit[j,w]["conditional"][p]["feature"] for j,w,p in a["protected"]],dtype=torch.float32)
        candidates=[]
        for group in itertools.combinations(f["train_keys"],2):
            rows=[(j,w,p) for j,w,p in a["selected"] if (w in ("A","B") and p==0) or j in group]
            X=torch.tensor([fit[j,w]["conditional"][p]["feature"] for j,w,p in rows],dtype=torch.float32)
            Y=torch.tensor([vocab.index(fit[j,w]["target"] if p==0 else f["eos_id"]) for j,w,p in rows],dtype=torch.long)
            _,r=solve(W,X,Y,T,MaxMinPolicy(row_contract="diverse"))
            candidates.append(dict(nonanswer_keys=group,fit_rows=len(rows),known_rows=sum(w in ("A","B") for j,w,p in rows),
                status=r["status"],upper=r["dual_upper"],lower=r["native_fp32_primal_lower"]))
        out.append(dict(seed=f["seed"],candidates=candidates))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=run(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="DETACHED_TRAIN_ONLY_CORESET_NO_INSTALL",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],max(c["upper"] for c in r["candidates"]))
if __name__=="__main__":main()
