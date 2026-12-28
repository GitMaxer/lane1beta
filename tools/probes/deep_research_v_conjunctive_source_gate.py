#!/usr/bin/env python3
"""Source-calibrated shadow gate on actual V271 and V285 native votes."""
import argparse,json,sys,itertools
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tokenizers import Tokenizer
from ziwago.research.conjunctive_source_gate import ConjunctiveSourceGate
from tools.probes.deep_research_v_public_bpe import check_assets
def load(path,nums,oracle):
    owners=[]
    for i in nums:
        family=json.loads((path/f"family_{i}.json").read_text());rows=family["rows"]
        # The previous actual owner probe verified each exact source prompt
        # against native source key and public BPE oracle before capturing votes.
        # Only authored source text, no target IDs, determines this index.
        docs={r["target_episode"]:oracle.encode(" "+r["prompt"],add_special_tokens=False).ids for r in rows if r["kind"]=="exact"}
        for r in rows:r["query"]=oracle.encode(" "+r["prompt"],add_special_tokens=False).ids
        owners.append(dict(family=family["family"],docs=docs,rows=rows))
    return owners
def fit_invariant(owners):
    return set.intersection(*(set.intersection(*(set(d) for d in o["docs"].values())) for o in owners))
def score(owners,policy,invariant):
    by={};total=dict(correct=0,wrong=0,novel_false=0,accepted=0)
    for o in owners:
        for r in o["rows"]:
            q=[v for v in r["votes"] if not v["prefix"]]
            comparisons=q[0]["comparisons"] if q else []
            a=policy.select(o["docs"],r["query"],comparisons,invariant);t=r["target_episode"];m=by.setdefault(r["kind"],dict(n=0,correct=0,wrong=0,novel_false=0,accepted=0));m["n"]+=1
            if a is None:continue
            m["accepted"]+=1;total["accepted"]+=1;k="novel_false" if t is None else "correct" if a==t else "wrong";m[k]+=1;total[k]+=1
    return dict(**total,by_kind=by)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--primary",type=Path,required=True);q.add_argument("--adaptive",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    check_assets(a.assets);oracle=Tokenizer.from_file(str(a.assets/"tokenizer.json"));cal=load(a.primary,(0,1),oracle);reserve=load(a.primary,(2,3),oracle);adapt=load(a.adaptive,(2,3),oracle);invariant=fit_invariant(cal)
    grid=[]
    for o,c,p,f in itertools.product((.5,.75,1.),(.5,.75,1.),(.5,.75,1.),(0.,.01,.05,.1)):
        policy=ConjunctiveSourceGate(o,c,p,f);m=score(cal,policy,invariant);grid.append((policy,m))
    feasible=[(p,m) for p,m in grid if not m["wrong"] and not m["novel_false"]]
    policy,fit=max(feasible,key=lambda x:(x[1]["correct"],x[0].context_coverage,x[0].object_coverage,x[0].purity,x[0].strength))
    s=dict(policy=asdict(policy),calibration=fit,primary_reserve=score(reserve,policy,invariant),adaptive_reserve=score(adapt,policy,invariant),invariant_ids=sorted(invariant),grid_count=len(grid),actual_new_ticks=0,release_permitted=False)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
