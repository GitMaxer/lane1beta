"""Recompute all reported measurements from the exact per-seed native ledger."""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
import argparse,gzip,json,math
import numpy as np

def load(paths):
    rows=[]
    for p in paths:
        b=Path(p).read_bytes()
        if str(p).endswith(".gz"):b=gzip.decompress(b)
        for line in b.splitlines():rows.append(json.loads(line))
    return rows

LAYERS=("D_raw","D_drive","D_plateau","formal_l5","deep_l5_l6","mesh","features")
def contrast(a,b):
    if a is None or b is None:return None
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    if a.shape!=b.shape:raise ValueError("unmatched measurement")
    return dict(cosine_distance=None if min(na,nb)<1e-12 else float(1.-np.clip(a@b/(na*nb),-1.,1.)),
                relative_l2=float(np.linalg.norm(a-b)/max(1e-12,na+nb)),
                norm_a=float(na),norm_b=float(nb))
def compare(a,b):
    return {k:contrast(a[k],b[k]) for k in LAYERS}

def analyze(rows):
    by=defaultdict(list)
    for r in rows:by[r["seed"]].append(r)
    result=[]
    for seed,ss in sorted(by.items()):
        st=next(r for r in ss if r["stage"]=="start")
        cases={c["id"]:c for c in st["cases"]}
        prompts={c["prompt"]:c for c in st["cases"]}
        modes=sorted(set(r["mode"] for r in ss if "mode" in r and r["stage"]=="train_A"))
        completed=any(r["stage"]=="complete" for r in ss)
        for mode in modes:
            mm={r["stage"]:r for r in ss if r.get("mode")==mode}
            item=dict(seed=seed,mode=mode,seed_completed=completed,
                      arm_restored="arm_restored" in mm,stage_counts={},training={},credit={},retention={},contrasts=[])
            for stage in ("after_A","after_B"):
                if stage not in mm:continue
                rr=mm[stage]
                counts=defaultdict(Counter)
                raw=[]
                for c in rr["report"]["rows"]:
                    ref=cases[c["case_id"]];target=ref["targets"];got=c["decision_ids"]
                    n=0
                    for a,b in zip(target,got):
                        if a!=b:break
                        n+=1
                    for group in ("all",ref["family"],ref["split"],ref["family"]+"-"+ref["split"]):
                        z=counts[group]
                        z["cases"]+=1;z["first"]+=n>=1;z["two"]+=n>=2;z["content"]+=n==len(target)
                        z["complete"]+=c["completed_correct"];z["immediate_eos"]+=c["immediate_eos"]
                        z["events_missing"]+=c["eventless_decisions"]
                    raw.append(dict(case=c["case_id"],output=c["observed_output"],decisions=got,
                                    finish=c["finish_reason"],correct=c["completed_correct"]))
                item["stage_counts"][stage]={"counts":{k:dict(v) for k,v in counts.items()},"outputs":raw}
                # Last four contexts in afterB are frozen, standardized-prefix
                # diagnostics added after free generation returned and rolled back.
                routes=rr["route_records"]
                free_routes=[x for x in routes if x["wave4"].get("diagnostic") is None]
                a=[(prompts[x["prompt"]]["split"],x["wave4"]["retained_context_recalled"],x["first_trace_withheld"])
                   for x in free_routes if x["prompt"] in prompts and "first_trace_withheld" in x]
                item["retention"][stage]={"sessions":len(a),"recalled":sum(v for _,v,_ in a),
                    "train_recalled":sum(v for s,v,_ in a if s=="train"),
                    "held_recalled":sum(v for s,v,_ in a if s=="held"),
                    "first_trace_reinstated":sum(not w for _,_,w in a)}
                if stage=="after_B":
                    panel={prompts[x["prompt"]]["id"]:x["wave4"]["forward"] for x in routes if x["wave4"].get("diagnostic")=="shared_prefix"}
                    d7=[x for x in routes if x["wave4"].get("diagnostic")=="no_retained_D7"]
                    if d7:
                        x,y=panel["B-train-1"][0],d7[0]["wave4"]["forward"][0]
                        item["contrasts"].append(dict(kind="retained_D7_ablation",layers=compare(x,y),winners=[x["winners"],y["winners"]],top_ids=[x["top_ids"],y["top_ids"]]))
                    for split in ("train","held"):
                        a,b=panel["B-"+split+"-1"],panel["B-"+split+"--1"]
                        if [x["pos"] for x in a]!=[0,1,2] or [x["pos"] for x in b]!=[0,1,2]:
                            raise ValueError("frozen shared-prefix panel incomplete")
                        for pos,(x,y) in enumerate(zip(a,b)):
                            item["contrasts"].append(dict(kind="same_scene_role_swap",split=split,pos=pos,
                                layers=compare(x,y),winners=[x["winners"],y["winners"]],
                                top_ids=[x["top_ids"],y["top_ids"]]))
                        for name,seq in (("plus",a),("minus",b)):
                            for pos in (1,2):
                                item["contrasts"].append(dict(kind="same_role_position",split=split,role=name,pos=pos,
                                    layers=compare(seq[0],seq[pos]),winners=[seq[0]["winners"],seq[pos]["winners"]]))
            for stage in ("train_A","train_B"):
                if stage not in mm:continue
                rr=mm[stage];train=rr["training"]
                fields=("response_tokens_trained","eos_targets_trained","spiking_token_updates",
                        "spiking_eventless_tokens","synaptic_mesh_update_norm_sum","spiking_readout_applied_delta_norm_sum")
                item["training"][stage]=dict(ticks=rr["ticks"],**{k:sum(t.get(k,0) for t in train) for k in fields})
                recs=[c for r in rr["routes"] for c in r["wave4"]["credit"]]
                receivers=defaultdict(Counter)
                phases=Counter()
                for c in recs:
                    phases[c["phase"]]+=1
                    phases[c["phase"]+"_updates"]+=c["updated"]
                    for s in c["receivers"]:
                        k=s["kind"]+"/"+s["phase"];z=receivers[k]
                        z["calls"]+=1;z["changed"]+=s["delta_norm"]>1e-10
                        z["before_norm"]+=s["norm_before"];z["after_norm"]+=s["norm_after"]
                        z["delta_norm"]+=s["delta_norm"];z["budget_violations"]+=s["norm_after"]>s["norm_before"]+1e-6
                        if "branch_l1" in s:
                            for i,v in enumerate(s["branch_l1"]):z[f"D{i+1}_l1"]+=v
                item["credit"][stage]=dict(tokens=len(recs),phases=dict(phases),
                    retained_queries=sum(c["retained_query"] for c in recs),
                    applied_basal=sum(sum(c["applied_basal"]) for c in recs),
                    applied_apical=sum(sum(c["applied_apical"]) for c in recs),
                    receivers={k:dict(v) for k,v in receivers.items()})
            for i,b in enumerate(ss):
                if b["stage"]=="fallback_no_grant" and b["mode"]==mode:
                    a=ss[i-1]
                    if a["stage"]!="fallback_stock":raise ValueError("unpaired revocation control")
                    item["no_grant_same_owner"]=(a["owner_sha"]==b["owner_sha"] and a["report"]["rows"]==b["report"]["rows"])
            result.append(item)
    return dict(seeds=sorted(by),arms=result)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+");p.add_argument("--out",type=Path);a=p.parse_args()
    result=analyze(load(a.raw))
    s=json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if a.out:a.out.write_text(s)
    else:print(s,end="")
