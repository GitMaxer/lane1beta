"""Lossless Wave 5 native ledger -> explicit acquisition and causal-factor metrics."""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
import argparse,gzip,json
import numpy as np
LAYERS=("D_raw","D_drive","D_plateau","formal_l5","deep_l5_l6","mesh","features","read_features")
def read(paths):
    chunks=[]
    for p in paths:
        b=Path(p).read_bytes()
        if str(p).endswith(".gz"):b=gzip.decompress(b)
        chunks.append(b)
    return [json.loads(l) for l in b"".join(chunks).splitlines()]

def distance(a,b):
    if a is None or b is None:return None
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.shape!=b.shape:raise ValueError("unmatched physical signatures")
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    return dict(relative_l2=float(np.linalg.norm(a-b)/max(1e-12,na+nb)),
                cosine_distance=None if min(na,nb)<1e-12 else float(1-np.clip(a@b/(na*nb),-1,1)),
                norm_a=float(na),norm_b=float(nb))
def count(row,case):
    ref=case["targets"];got=row["decision_ids"];n=0
    for a,b in zip(ref,got):
        if a!=b:break
        n+=1
    # Position 3 has different true targets for short vs long answers. This
    # diagnostic never feeds references into the free generation path.
    target3=50256 if len(ref)==3 else ref[3]
    reached3=len(got)>3;correct_prefix3=(n>=3 and reached3)
    return Counter(cases=1,first=int(n>=1),two=int(n>=2),reference_prefix=int(n==len(ref)),content=int(row["content_exact"]),
        learned_eos=int(row["learned_eos"]),token_budget=int(row["finish_reason"]=="token_budget"),
        complete=int(row["completed_correct"]),immediate_eos=int(row["immediate_eos"]),
        early_eos=int(50256 in got and got.index(50256)<len(ref)),
        eos_at_length=int(len(got)>len(ref) and got[len(ref)]==50256),
        pos3_reached=int(reached3),pos3_exact=int(reached3 and got[3]==target3),
        pos3_correct_prefix=int(correct_prefix3),
        pos3_exact_given_prefix=int(correct_prefix3 and got[3]==target3),
        eventless=row["eventless_decisions"])

def receipt_stats(sessions):
    all_c=[c for r in sessions for c in r["wave5"]["credit"]]
    all_b=[c for r in sessions for c in r["wave5"].get("contrast_audit",[])]
    all_t=[c for r in sessions for c in r["wave5"].get("threshold_audit",[])]
    rec=defaultdict(Counter)
    for c in all_c:
        for u in c["receivers"]:
            v=rec[u["kind"]]
            v["calls"]+=1;v["changed"]+=u["delta_norm"]>1e-10
            v["before_norm"]+=u["norm_before"];v["after_norm"]+=u["norm_after"]
            v["budget_violations"]+=u["norm_after"]>u["norm_before"]+1e-6
    return dict(calls=len(all_c),updates=sum(c["updated"] for c in all_c),
                phase_calls=dict(Counter(c["phase"] for c in all_c)),
                skipped_by_phase=dict(Counter(c["phase"] for c in all_c if not c["updated"])),
                skipped_by_reason=dict(Counter(str(c["skip"]) for c in all_c if not c["updated"])),
                retained=sum(c["retained"] for c in all_c),
                applied_basal=sum(sum(c["applied_basal"]) for c in all_c),
                applied_apical=sum(sum(c["applied_apical"]) for c in all_c),
                native_mesh=sum(c["native_mesh_norm"] for c in all_c),
                native_readout=sum(c["native_readout_norm"] for c in all_c),
                per_receiver={k:dict(v) for k,v in rec.items()},
                contrast_calls=len(all_b),contrast_changed=sum(c["change"]>1e-8 for c in all_b),
                contrast_violations=sum(c["sum_violation"] for c in all_b),
                threshold_calls=len(all_t),threshold_max=max([c["max_mv"] for c in all_t],default=0.))
def analysis(rows):
    by=defaultdict(list)
    for r in rows:by[r["seed"]].append(r)
    result=[]
    for seed,ss in sorted(by.items()):
        st=next(r for r in ss if r["stage"]=="start")
        cases={c["id"]:c for c in st["cases"]};prompts={c["prompt"]:c for c in st["cases"]}
        for mode in ("full","frame","wave4"):
            mm={r["stage"]:r for r in ss if r.get("mode")==mode}
            if "train_A" not in mm:continue
            arm=dict(seed=seed,mode=mode,arm_restored="arm_restored" in mm,stage_counts={},training={},
                     credit={},D7={},contrast=[],factors=[],retention={})
            for stage in ("after_A","after_B"):
                if stage not in mm:continue
                rr=mm[stage];groups=defaultdict(Counter);raw=[]
                for c in rr["report"]["rows"]:
                    ref=cases[c["case_id"]];z=count(c,ref)
                    for group in ("all",ref["family"],ref["split"],ref["family"]+"-"+ref["split"],"len"+str(len(ref["targets"]))):
                        groups[group].update(z)
                    if c["case_id"].startswith("B-held2"):
                        groups["extra_scene"].update(z)
                    raw.append(dict(case=c["case_id"],output=c["observed_output"],decisions=c["decision_ids"],finish=c["finish_reason"],correct=c["completed_correct"]))
                assert groups["all"]["complete"]==rr["report"]["completed_correct"]
                assert groups["all"]["content"]==rr["report"]["content_exact"]
                arm["stage_counts"][stage]={"counts":{k:dict(v) for k,v in groups.items()},"outputs":raw}
                sessions=rr["route_records"]
                ret=defaultdict(Counter)
                for q in sessions:
                    if q["wave5"]["diagnostic"] is not None or q["prompt"] not in prompts:continue
                    ret[prompts[q["prompt"]]["split"]][q["wave5"]["retained_context"]]+=1
                arm["D7"][stage]={k:dict(v) for k,v in ret.items()}
                if stage!="after_B":continue
                variants=defaultdict(list)
                for q in sessions:
                    dg=q["wave5"]["diagnostic"]
                    if dg and dg.startswith("contrast:"):
                        variants[dg].append(q)
                for name,qs in sorted(variants.items()):
                    if len(qs)!=2 or any(len(q["wave5"]["forward"])!=1 for q in qs):raise ValueError("incomplete contrast pair")
                    a,b=[q["wave5"]["forward"][0] for q in qs]
                    fields=[z for q in qs for x in q["wave5"]["forward"] for c in x["chemistry"] for z in c["zone_state"]]
                    arm["contrast"].append(dict(variant=name,winners=[a["winners"],b["winners"]],
                        roles=[q["wave5"]["role"] for q in qs],top_ids=[a["top_ids"],b["top_ids"]],
                        layers={k:distance(a[k],b[k]) for k in LAYERS},
                        chemistry_atp_range=[min(z[0] for z in fields),max(z[0] for z in fields)] if fields else None,
                        receipt=receipt_stats(qs)))
                for factor in rr["report"].get("wave5_frozen_credit_factors",[]):
                    q=[s for s in sessions if s["wave5"]["diagnostic"]=="factor:"+factor["factor"]]
                    arm["factors"].append(dict(**factor,receipt=receipt_stats(q),recall=[s["wave5"]["retained_context"] for s in q]))
            for stage in ("train_A","train_B"):
                if stage not in mm:continue
                rr=mm[stage];tr=rr["training"]
                keys=("spiking_token_updates","spiking_eventless_tokens","synaptic_mesh_update_norm_sum","spiking_readout_applied_delta_norm_sum")
                arm["training"][stage]=dict(ticks=rr["ticks"],**{k:sum(t.get(k,0) for t in tr) for k in keys})
                arm["credit"][stage]=receipt_stats(rr["routes"])
            if "after_A" in arm["stage_counts"] and "after_B" in arm["stage_counts"]:
                a,b=[{r["case"]:r for r in arm["stage_counts"][k]["outputs"] if r["case"].startswith("A-")} for k in ("after_A","after_B")]
                for name,L in (("first",1),("two",2),("complete",None)):
                    def valid(r,k):return r["correct"] if L is None else r["decisions"][:L]==cases[k]["targets"][:L]
                    before={k for k,r in a.items() if valid(r,k)}
                    retained={k for k in before if valid(b[k],k)}
                    arm["retention"][name]={"before":len(before),"retained":len(retained),"cases":sorted(retained)}
            for i,b in enumerate(ss):
                if b["stage"]=="fallback_no_grant" and b["mode"]==mode:
                    a=ss[i-1]
                    arm["no_grant"]=(a["stage"]=="fallback_stock" and a["owner_sha"]==b["owner_sha"] and a["report"]["rows"]==b["report"]["rows"])
            result.append(arm)
    return dict(seeds=sorted(by),arms=result)
def aggregate(s):
    out={}
    for mode in ("wave4","frame","full"):
        a=[r for r in s["arms"] if r["mode"]==mode]
        if not a:continue
        row=dict(stages={},retention={},training=Counter(),D7=defaultdict(Counter),restored=sum(r["arm_restored"] for r in a),no_grant=sum(r.get("no_grant",False) for r in a))
        for stage in ("after_A","after_B"):
            groups=defaultdict(Counter)
            for x in a:
                for k,v in x["stage_counts"].get(stage,{}).get("counts",{}).items():groups[k].update(v)
            row["stages"][stage]={k:dict(v) for k,v in groups.items()}
        for name in ("first","two","complete"):
            row["retention"][name]={k:sum(r["retention"].get(name,{}).get(k,0) for r in a) for k in ("before","retained")}
        for x in a:
            for t in x["training"].values():row["training"].update(t)
            for k,v in x["D7"].get("after_B",{}).items():row["D7"][k].update(v)
        out[mode]=row
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+");p.add_argument("--out",type=Path);a=p.parse_args()
    s=analysis(read(a.raw));r=json.dumps(dict(**s,aggregate=aggregate(s)),ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if a.out:a.out.write_text(r)
    else:print(r,end="")
