"""Reproduce CPython pre-3.12 accumulation and verify portable historical fusion."""
import argparse,gzip,hashlib,json,math,random
from fractions import Fraction
from pathlib import Path
import numpy as np
from ziwago.research.cam_sensory_modal_fusion import rank_modal
from tools.probes.cam_sensory_modal_fusion_audit import audit

def legacy_rank(rows,weights):
    result=[]
    for eid,x in rows:
        acc=0.
        for v,w in zip(x,weights,strict=True):acc+=v*w
        result.append((eid,acc))
    return sorted(result,key=lambda r:(-r[1],r[0]))

def verify(raw):
    historical=audit(raw)
    obs=[(label,r["modalities"]) for f in raw["development"] for p in f["panels"] for label,r in zip(p["labels"],p["arms"]["observe"]["rows"],strict=True)]
    y=np.array([-1 if v is None else v for v,_ in obs]);cache={};bad=[];rank_diffs=0;portable_grid=0
    for mode in ("raw","fusion"):
        for t in raw["calibration"][mode+"_trials"]:
            weights=tuple(t["weights"])
            if weights not in cache:
                original=[legacy_rank(m,weights) for _,m in obs];new=[rank_modal(m,weights) for _,m in obs]
                rank_diffs+=sum(a!=b for a,b in zip(original,new,strict=True))
                def pack(rows):return (np.array([r[0][0] for r in rows]),np.array([r[0][1] for r in rows]),np.array([r[0][1]-r[1][1] for r in rows]))
                cache[weights]=(pack(original),pack(new))
            out=[]
            for ids,s,g in cache[weights]:
                admit=(s>=t["threshold"])&(g>0)&(g>=t["margin"])
                out.append((int((admit&(y==ids)).sum()),int((admit&(y>=0)&(y!=ids)).sum()),int((admit&(y<0)).sum())))
            expected=(t["correct"],t["wrong"],t["unknown"]);assert out[1]==expected;portable_grid+=1
            if out[0]!=expected:bad.append(dict(trial=t,legacy_counts=out[0],portable_counts=out[1]))
    held=legacy_diff=0
    for f in raw["held"]:
        for p in f["panels"]:
            for mode in ("raw_cal","fusion"):
                pol=raw["policies"][mode];w=tuple(pol["modal_weights"])
                for r in p["arms"][mode]["rows"]:
                    expected=r["ranks"]["modal_fusion"]
                    assert [list(x) for x in rank_modal(r["modalities"],w)]==expected
                    legacy_diff+=([list(x) for x in legacy_rank(r["modalities"],w)]!=expected)
                    held+=1
    # Independent exact rational sum on the binary64 products, then
    # one round to binary64, deterministic sample of actual DEV scores.
    rng=random.Random(135136);samples=4096
    for _ in range(samples):
        _,modal=obs[rng.randrange(len(obs))];eid,x=modal[rng.randrange(len(modal))]
        w=list(cache)[rng.randrange(len(cache))]
        exact=float(sum((Fraction.from_float(a*b) for a,b in zip(x,w,strict=True)),Fraction(0)))
        assert rank_modal([(eid,x)],w)[0][1]==exact
    assert len(bad)==14 and rank_diffs==5739 and legacy_diff==0 and portable_grid==693
    return dict(portable_grid_matches=portable_grid,legacy_grid_mismatches=len(bad),legacy_dev_rank_panel_differences=rank_diffs,
        portable_held_rank_matches=held,legacy_held_rank_differences=legacy_diff,exact_rational_product_sum_checks=samples,
        failing_legacy_rows=bad,original_archive_summary=historical["summary"])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());result=verify(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="HISTORICAL_MODAL_FUSION_PORTABILITY",raw_sha256=hashlib.sha256(buf).hexdigest(),
                                    **result),f,indent=2,allow_nan=False)
    print({k:v for k,v in result.items() if k not in ("failing_legacy_rows","original_archive_summary")},flush=True)
if __name__=="__main__":main()
