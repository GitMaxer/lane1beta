"""Lossless deterministic sharding and aggregate audit of completed CPU runs."""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
import argparse,gzip,json
import numpy as np
from analyze import analyze,load,LAYERS

EXPECTED_SEEDS=(8311,8317)
MODES=("causal","sham","typed","stock")
ORDER=("before_A","train_A","after_A","train_B","after_B",
       "fallback_stock","fallback_no_grant","arm_restored")

def source_lines(path):
    records=[]
    for line in path.read_bytes().splitlines(keepends=True):
        records.append((json.loads(line),line))
    return records

def shard(raw,dest):
    recs=source_lines(raw)
    if sorted({r["seed"] for r,_ in recs})!=list(EXPECTED_SEEDS):
        raise ValueError("two named CPU seeds required")
    files=[]
    for seed in EXPECTED_SEEDS:
        lines=[(r,l) for r,l in recs if r["seed"]==seed]
        if len(lines)!=34 or lines[0][0]["stage"]!="start" or lines[-1][0]["stage"]!="complete":
            raise ValueError("incomplete seed")
        if any(r["device"]!="cpu" for r,_ in lines if "device" in r):
            raise ValueError("not native CPU")
        for i,mode in enumerate(MODES):
            start=1+i*len(ORDER);end=start+len(ORDER)
            mode_rows=lines[start:end]
            if tuple(r["stage"] for r,_ in mode_rows)!=ORDER:
                raise ValueError("wrong stage order")
            if any(r["mode"]!=mode for r,_ in mode_rows if r["stage"]!="fallback_stock"):
                raise ValueError("wrong arm")
            if i==0:mode_rows=[lines[0]]+mode_rows
            if i==len(MODES)-1:mode_rows+=[lines[-1]]
            p=dest/f"native_cpu_seed{seed}_{i:02d}_{mode}.jsonl.gz"
            blob=gzip.compress(b"".join(l for _,l in mode_rows),mtime=0)
            if p.exists() and p.read_bytes()!=blob:raise ValueError("existing evidence differs")
            p.write_bytes(blob);files.append(p)
    if b"".join(gzip.decompress(p.read_bytes()) for p in files)!=raw.read_bytes():
        raise ValueError("non-lossless seed/arm partition")
    return files

def aggregate(rows,summary,parent_dir):
    arms=summary["arms"]
    out=dict(seeds=summary["seeds"],seed_runs=[],arms={},matched_before_training=[],
             parent_decision_regression=[],retained_D7_ablation=[])
    parent={}
    for p in sorted(parent_dir.glob("balanced_cpu_seed*.jsonl.gz")):
        for r in load([p]):
            if r["stage"] in ("before_A","after_A","after_B"):
                parent[(r["seed"],r["mode"],r["stage"])]=r
    for seed in EXPECTED_SEEDS:
        ss=[r for r in rows if r["seed"]==seed]
        c=ss[-1];out["seed_runs"].append({k:c[k] for k in ("seed","seconds","peak_rss_kib","training_ticks")})
        initial={r["mode"]:r for r in ss if r["stage"]=="before_A"}
        out["matched_before_training"].append(dict(seed=seed,
             typed_causal_sham_exact_rows=initial["typed"]["report"]["rows"]==initial["causal"]["report"]["rows"]==initial["sham"]["report"]["rows"]))
        for r in ss:
            k=(seed,r.get("mode"),r["stage"])
            if k not in parent:continue
            rr=r["report"]["rows"];pr=parent[k]["report"]["rows"]
            if [x["case_id"] for x in rr]!=[x["case_id"] for x in pr]:raise ValueError("parent cases differ")
            out["parent_decision_regression"].append(dict(seed=seed,arm=k[1],stage=k[2],
                 exact=sum(x["decision_ids"]==y["decision_ids"] for x,y in zip(rr,pr)),total=len(rr)))
    for mode in MODES:
        mm=[a for a in arms if a["mode"]==mode]
        item=dict(training=Counter(),stages={},receiver_calls={},retention=Counter(),
                  arms_restored=sum(a["arm_restored"] for a in mm),
                  exact_no_grant=sum(a.get("no_grant_same_owner",False) for a in mm),
                  phase_calls=Counter(),role_swap=[])
        for stage in ("after_A","after_B"):
            groups=defaultdict(Counter)
            for a in mm:
                for k,v in a["stage_counts"][stage]["counts"].items():groups[k].update(v)
            item["stages"][stage]={k:dict(v) for k,v in groups.items()}
        for a in mm:
            for t in a["training"].values():item["training"].update(t)
            for t in a["credit"].values():
                item["phase_calls"].update(t["phases"])
                for k,v in t["receivers"].items():
                    kind,phase=k.split("/")
                    item["receiver_calls"].setdefault(kind,Counter()).update(v)
            item["retention"].update(a["retention"]["after_B"])
            for p in a["contrasts"]:
                if p["kind"]=="retained_D7_ablation":
                    out["retained_D7_ablation"].append(dict(seed=a["seed"],mode=mode,**p))
        for pos in range(3):
            q=[x for a in mm for x in a["contrasts"] if x["kind"]=="same_scene_role_swap" and x["pos"]==pos]
            item["role_swap"].append(dict(pos=pos,pairs=len(q),both_eventful=sum(min(x["winners"])>0 for x in q),
                both_eventless=sum(max(x["winners"])==0 for x in q),
                median_relative_l2={k:float(np.median([x["layers"][k]["relative_l2"] for x in q if x["layers"][k] is not None]))
                                    if any(x["layers"][k] is not None for x in q) else None for k in LAYERS}))
        out["arms"][mode]=item
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--dest",type=Path,default=Path(__file__).parent);a=p.parse_args()
    files=shard(a.raw,a.dest)
    rows=load(files);s=analyze(rows)
    if len(s["arms"])!=8 or any(not v["arm_restored"] or not v["seed_completed"] for v in s["arms"]):
        raise ValueError("unrestored/excluded arm")
    (a.dest/"native_cpu_summary.json.gz").write_bytes(gzip.compress((json.dumps(s,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode(),mtime=0))
    ag=aggregate(rows,s,a.dest.parent/"wave3")
    (a.dest/"native_cpu_aggregate.json").write_text(json.dumps(ag,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"seeds":s["seeds"],"arm_count":len(s["arms"]),"shards":[p.name for p in files]}))
if __name__=="__main__":main()
