"""Offline-only train-key hypothetical explicit refusal margin envelope.

Halt is a registered fixture token, not a learned refusal or a decoder rule.
Do not install candidates; do not use held keys to choose a policy.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from tools.probes.cam_source_credit_feasibility import certify

def run(raw,refusal_id=26):
    out=[]
    for f in raw["fixtures"]:
        if f["admission"]!="admitted":out.append(dict(seed=f["seed"],status=f["admission"]));continue
        fit={(r["key"],r["world"]):r for r in f["fit"]}
        ordinary={(r["key"],r["world"]):r for r in f["arms"]["ordinary"]["evaluation"]}
        vocab=f["fit"][0]["observed"][0]["vocab"]
        assert refusal_id in vocab and refusal_id!=f["eos_id"] and all(r["target"]!=refusal_id for r in fit.values())
        X=[];Y=[];T=[fit[tuple(k)]["conditional"][1]["feature"] for k in f["terminal_selected"]]
        selected=[];skip=[];overlap=[]
        for key in sorted({k for k,w in f["selected"]}):
            pair=[fit[key,w] for w in ("A","B")]
            invalid=[ordinary[key,w] for w in ("conflict","unknown")]
            assert all(r["expected"] is None and not r["decision"]["allowed_ids"] and not r["observed"][0]["sources"] for r in invalid)
            if not all(r["observed"][0]["eventful"] for r in invalid):
                skip.append(key);continue
            for r in pair+invalid:
                X.append(r["observed"][0]["feature"]);Y.append(vocab.index(r["target"] if r["expected"] is not None else refusal_id))
                selected.append(dict(key=key,world=r["world"],hypothetical_refusal=r["expected"] is None))
            x=np.asarray([r["observed"][0]["feature"] for r in pair+invalid],np.float64)
            t=np.asarray(T,np.float64);_,s,vh=np.linalg.svd(t,full_matrices=False)
            Q=vh[:int((s>max(1e-10,s.max()*1e-7)).sum())].T
            P=x-(x@Q)@Q.T
            overlap.append(dict(key=key,projected_known_invalid_min_difference=float(min(np.linalg.norm(P[i]-P[j]) for i in (0,1) for j in (2,3))),
                                projected_invalid_difference=float(np.linalg.norm(P[2]-P[3]))))
        if not X or not T:out.append(dict(seed=f["seed"],status="no_actual_eventful_invalid_fit_pair",skipped_keys=skip));continue
        r=certify(f["start_projector"],X,Y,T);r["solver_status"]=r.pop("status")
        out.append(dict(seed=f["seed"],status="hypothetical_fit_only",selected=selected,skipped_keys=skip,refusal_token_id=refusal_id,
            overlap=overlap,**r))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    r=dict(status="HYPOTHETICAL_TRAIN_ONLY_REFUSAL_ENVELOPE_NO_INSTALL",raw_sha256=hashlib.sha256(buf).hexdigest(),live_install=False,actual_refusal_training=False,rows=run(json.loads(buf)))
    with a.out.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    for x in r["rows"]:print({k:v for k,v in x.items() if k not in ("dual_weights","fit_target_margins")})
if __name__=="__main__":main()
