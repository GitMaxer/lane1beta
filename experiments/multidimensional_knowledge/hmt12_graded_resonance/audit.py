"""HMT12 explicit synthetic contract audit or actual small Flat campaign."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from test_event_conditioned_graded_resonance import controlled,native_campaign,g


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    kinds=("positive","nonlocal","spike_pattern","source_switch","silent","phase_miss","phase_null",
        "logit_only","even","chemistry","small_score","reverse","incoherent","prefix","sham","pre_event")
    counts=Counter();rows=[]
    for seed in seeds:
        for kind in kinds:
            z,bank,b,p,obs=controlled(kind,seed=seed)
            if kind in ("prefix","sham","pre_event"):
                try:g.assess(z.r,bank,b,p,obs,target=10)
                except ValueError as exc:
                    counts[kind]+=1;rows.append(dict(seed=seed,kind=kind,status="integrity_refused",reason=str(exc)));continue
                raise AssertionError("integrity control accepted")
            v=g.assess(z.r,bank,b,p,obs,target=10)
            assert (v.status=="phase_graded_hypothesis")== (kind=="positive"),(seed,kind,v.status)
            counts[kind]+=1;rows.append(dict(seed=seed,kind=kind,status=v.status,contrasts=[c.status for c in v.contrasts],
                evidence_sha=v.evidence_sha))
    return dict(origin="synthetic_only",native_execution=False,seed_count=len(seeds),case_count=len(rows),
        recognized_positive=sum(v['status']=='phase_graded_hypothesis' for v in rows),
        negative_controls_passed=sum(v['status']!='phase_graded_hypothesis' for v in rows),
        kinds=dict(counts),qualified_skills=0,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--native",action="store_true");args=p.parse_args()
    print(json.dumps(native_campaign(full=True,raw=True) if args.native else audit(),sort_keys=True,indent=2))
