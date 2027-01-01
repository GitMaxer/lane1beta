"""HMT10 reproducible arithmetic audit or actual Flat controlled role campaign."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from test_precision_harmonic_morphogenesis import fixture,native_campaign,d


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    scales=(1.,.1,.03,.01,.003,.0001)
    results=[];hist=Counter()
    for seed in seeds:
        for scale in scales:
            z,bank=fixture(seed,scale);b=z.boundary(10)
            p=d.propose(z.r,bank,b)
            stock=any(v.mode=="stock" for v in p.planes)
            selected=p.selected
            row=dict(seed=seed,projection_scale=scale,stock_any_plane=stock,
                     fixed_stock=p.planes[2*d.h.P].mode=="stock",
                     adaptive=selected is not None,mode=None if selected is None else selected.mode,
                     selected=None if selected is None else selected.address,
                     fractions=[] if selected is None else selected.levels,
                     max_roundoff_ratio=None if selected is None else selected.worst_error)
            if selected is not None:
                assert selected.worst_error<=1 and all(f<=1 for f in selected.levels)
                assert p.threshold==d.replace(bank.atlas.threshold_policy,levels=selected.levels)
                hist[selected.mode]+=1
            else:hist["abstain"]+=1
            results.append(row)
    return dict(origin="synthetic_numeric_only",native_execution=False,case_count=len(results),
                fixed_stock_ready=sum(r["fixed_stock"] for r in results),
                any_stock_ready=sum(r["stock_any_plane"] for r in results),
                all_plane_adaptive_ready=sum(r["adaptive"] for r in results),
                selected_modes=dict(hist),precision_recovered=sum(r["adaptive"] and not r["stock_any_plane"] for r in results),
                results=results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--native",action="store_true")
    args=p.parse_args()
    print(json.dumps(native_campaign(full=True,raw=True) if args.native else audit(),sort_keys=True,indent=2))
