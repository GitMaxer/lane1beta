"""Recompute HMT11 temporal contract evidence or run actual CPU Flat."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from test_event_aligned_harmonic_reachability import controlled,native_campaign,r


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    kinds=("advance","natural","silent","reverse","nonlocal","debt","chemistry","logit_only","prefix")
    hist=Counter();controls=Counter();rows=[]
    for seed in seeds:
        for kind in kinds:
            z,bank,b,plan,obs=controlled(kind,seed=seed,scale=.03)
            assert plan.status=="ready"
            e=r.assess(z.r,bank,b,plan,obs)
            actual=sum(v.status=="bracketed_temporal_hypothesis" for v in e.objectives)
            if kind=="advance":assert actual==2 and e.prefix_exact and e.status=="temporal_hypothesis_only"
            else:
                assert actual==0
                controls[kind]+=1
            hist[e.status]+=1
            rows.append(dict(seed=seed,kind=kind,status=e.status,prefix_exact=e.prefix_exact,
                temporal_brackets=actual,raw_cases=r.t._json_data(e.timing),
                evidence_sha=e.evidence_sha))
    return dict(origin="synthetic_only",native_execution=False,seed_count=len(seeds),case_count=len(rows),
                statuses=dict(hist),negative_controls_passed=dict(controls),
                qualified_temporal_brackets=sum(v["temporal_brackets"] for v in rows),
                qualified_skills=0,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--native",action="store_true")
    args=p.parse_args()
    print(json.dumps(native_campaign(full=True,raw=True) if args.native else audit(),sort_keys=True,indent=2))
