"""Independent aggregation of complete raw native observations; no acceptance claim."""
import argparse,json,gzip
from pathlib import Path
from hashlib import sha256
from collections import Counter
import math
def read(path):
    blob=Path(path).read_bytes();raw=gzip.decompress(blob) if str(path).endswith(".gz") else blob
    return blob,raw,[json.loads(l) for l in raw.splitlines()]
def metrics(records):
    out={}
    for k in ("channels_used","mean_shift","mean_voltage","mean_plateau","mean_drive","mean_raw"):
        if k=="channels_used":out[k]=[sum(r.get(k,[0]*7)[i] for r in records) for i in range(7)]
        else:
            count=sum(r.get("calls",0) for r in records)
            out[k]=[sum(r.get("calls",0)*r.get(k,[0]*7)[i] for r in records)/max(1,count) for i in range(7)]
    out["calls"]=sum(r.get("calls",0) for r in records)
    out["shift_l1"]=sum(r.get("shift_l1",0) for r in records)
    out["shift_l2_sum"]=sum(r.get("shift_l2_sum",0) for r in records)
    out["first_trace_withheld"]=all(r.get("first_trace_withheld",True) for r in records)
    out["route_status"]=dict(Counter(r["status"] for r in records))
    return out
def summarize(path,allow_partial=False):
    blob,raw,rows=read(path);result=[]
    for seed in sorted({r["seed"] for r in rows}):
        rr=[r for r in rows if r["seed"]==seed];start=rr[0]
        complete=[r for r in rr if r["stage"]=="complete"]
        if not complete and not allow_partial:raise ValueError("incomplete seed")
        modes=[];lo=1
        for i,r in enumerate(rr):
            if r["stage"]!="arm_restored":continue
            arm=rr[lo:i];lo=i+1
            by={x["stage"]:x for x in arm}
            assert len(arm)==7 and set(by)=={"before_A","train_A","after_A","train_B","after_B","fallback_stock","fallback_no_grant"}
            evals={}
            for st in ("before_A","after_A","after_B","fallback_stock","fallback_no_grant"):
                a=by[st]["report"]
                assert a["observed_rollout_receipts_verified"] and a["registered_vocab_count"]==50257
                evals[st]={k:a[k] for k in ("case_count","completed_correct","content_exact","immediate_eos","learned_eos","physical_ticks","empty")}
                evals[st]["finish_reasons"]=dict(Counter(x["finish_reason"] for x in a["rows"]))
                evals[st]["observed"]=[dict(case=x["case_id"],family=x["family_id"],output=x["observed_output"],
                    content_exact=x["content_exact"],completed_correct=x["completed_correct"],
                    finish=x["finish_reason"],ids=x["decision_ids"]) for x in a["rows"]]
            train={}
            for st in ("train_A","train_B"):
                x=by[st]
                train[st]=dict(ticks=x["ticks"],changed_readout=x["initial_W"]!=x["final_W"],
                               chemistry=x["chemistry"],curriculum=[])
                for t in x["training"]:
                    train[st]["curriculum"].append({k:t[k] for k in ("curriculum","spiking_token_updates",
                        "spiking_eventless_tokens","spiking_readout_applied_delta_norm_sum",
                        "spiking_mesh_vector_encoder_applied_delta_norm_sum","synaptic_mesh_update_norm_sum",
                        "response_tokens_trained","eos_targets_trained")})
                train[st]["branch"]=metrics(x["routes"])
            a,b=(by[k] for k in ("fallback_stock","fallback_no_grant"))
            am,bm=[metrics(x["route_records"]) for x in (a,b)]
            physical_equal=all(am[k]==bm[k] for k in ("calls","channels_used","mean_shift","mean_voltage","mean_plateau","mean_drive","mean_raw"))
            valid_fallback=any(any(v!=0 for v in x.get("profile",{}).get("scores",[])) for x in b["route_records"])
            modes.append(dict(mode=r["mode"],train=train,eval=evals,
                branch=metrics([p for x in arm if x["stage"] not in ("fallback_stock","fallback_no_grant") for p in x.get("routes",x.get("route_records",[]))]),
                active_fallback_profile=valid_fallback,fallback_branch_exact=physical_equal,
                fallback_exact=a["owner_sha"]==b["owner_sha"] and a["report"]["rows"]==b["report"]["rows"] and physical_equal,
                rollback_exact=r["owner"]==start["owner_sha"]))
        result.append(dict(seed=seed,device=start["device"],complete=bool(complete),
            seconds=complete[0]["seconds"] if complete else None,typing_cases=start["typing_cases"],
            profiles=start.get("branch_profiles",{}),modes=modes,runtime=start["native_runtime"],source_sha=start["source_sha"],
            fixed_dwell=start.get("fixed_dwell"),rounds=start["rounds"],content_first=start.get("content_first")))
    return dict(raw_sha256=sha256(raw).hexdigest(),artifact_sha256=sha256(blob).hexdigest(),
                raw_bytes=len(raw),row_count=len(rows),seeds=result,release_permitted=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw");p.add_argument("--allow-partial",action="store_true");a=p.parse_args()
    print(json.dumps(summarize(a.raw,a.allow_partial),sort_keys=True,indent=2,allow_nan=False))
