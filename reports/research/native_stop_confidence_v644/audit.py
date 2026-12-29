"""Retrospective native first-event score diagnostic, no threshold fitting."""
import json,math
from pathlib import Path
from collections import defaultdict
base=Path(__file__).resolve().parent
SOURCES=(
 ("native_role_crossover_v633","seed-6295.json","mixed"),
 ("native_role_crossover_v635","seed-6297.json","mixed"),
 ("native_scope_role_crossover_v639","seed-6297.json","B4"),
 ("native_scope_role_crossover_v639","seed-6297.json","mixed"),
 ("native_b4_retention_v641","seed-6297.json","mixed_B_protected"),
)
def auc(pos,neg):
    if not pos or not neg:return None
    return sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
def scores(row):
    d=row.get("raw_decisions",[])
    if not d or not d[0].get("eventful") or not d[0].get("raw_eos",{}).get("available"):return None
    r=d[0]["raw_eos"]
    v=tuple(float(x) for x in (-r["eos_margin"],r["eos_rank"],-r["eos_probability"]))
    if not all(math.isfinite(x) for x in v):raise ValueError("nonfinite native score")
    return v
def selective(items):
    g=defaultdict(list)
    for score,correct in items:g[score].append(correct)
    total=len(items)
    coverage=[];n=err=0
    for s,labels in sorted(g.items(),reverse=True):
        n+=len(labels);err+=sum(not x for x in labels)
        coverage.append(dict(coverage=n/total,risk=err/n))
    # Area of step curve, constant risk within tied group. Descriptive only.
    area=0.;last=0.
    for entry in coverage:
        area+=(entry["coverage"]-last)*entry["risk"];last=entry["coverage"]
    return dict(count=total,area=area if total else None,curve=coverage)
def summarize(g):
    known=[];unknown=[];negative=[]
    for group,v in g.items():
        for r in v["rows"]:
            item=(scores(r),bool(r["completed_correct"]))
            if group=="U":unknown.append(item)
            elif r["case_id"].startswith("scopeNeg-"):negative.append(item)
            else:known.append(item)
    inventories=dict(known=known,U=unknown,scopeNeg=negative)
    out={"counts":{k:dict(total=len(v),scoreable=sum(s is not None for s,_ in v)) for k,v in inventories.items()},"scores":{}}
    for i,name in enumerate(("negative_EOS_margin","EOS_rank","negative_EOS_probability")):
        def clean(v):return [(s[i],c) for s,c in v if s is not None]
        k=clean(known);u=clean(unknown);n=clean(negative)
        out["scores"][name]=dict(known_vs_U=auc([s for s,_ in k],[s for s,_ in u]),
           known_vs_scopeNeg=auc([s for s,_ in k],[s for s,_ in n]),
           correct_vs_wrong_known=auc([s for s,c in k if c],[s for s,c in k if not c]),
           known_only_selective=selective(k),
           known_U_scope_selective=selective(k+[(s,False) for s,_ in u+n]))
    return out
def main():
    report={}
    for folder,file,stage in SOURCES:
        d=json.loads((base.parent/folder/file).read_text());v=d["coupled_arms"]["slab_1"][stage]
        report[folder+"/"+stage]=dict(seed=d["seed"],raw=summarize(v["result"]),variant=summarize(v["role_crossover"]["guarded"]))
    (base/"AGGREGATE.json").write_text(json.dumps(report,indent=2))
    for k,v in report.items():
        print(k,{var:{name:tuple(round(q[x],3) if q[x] is not None else None for x in ("known_vs_U","known_vs_scopeNeg","correct_vs_wrong_known")) for name,q in v[var]["scores"].items()} for var in ("raw","variant")})
if __name__=="__main__":main()
