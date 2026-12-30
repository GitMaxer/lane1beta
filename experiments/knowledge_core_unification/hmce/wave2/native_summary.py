"""Summarize complete native logs without changing/qualifying original receipts."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

def summarize(path):
    data=Path(path).read_bytes()
    raw=gzip.decompress(data) if str(path).endswith(".gz") else data
    rows=[json.loads(line) for line in raw.splitlines()]
    result=[]
    for seed in sorted({r["seed"] for r in rows}):
        rr=[r for r in rows if r["seed"]==seed]
        start=rr[0];complete=[r for r in rr if r["stage"]=="complete"]
        if start["stage"]!="start" or len(complete)!=1:raise ValueError("incomplete seed")
        typing=Counter()
        for c in start["typing_cases"]:
            s=c["prediction"];expected="positive_proposal" if c["expected_sign"]==1 else "negative_proposal"
            typing["correct" if s==expected else "wrong" if s in ("positive_proposal","negative_proposal") else s]+=1
        modes=[]
        for i,r in enumerate(rr):
            if r["stage"]!="arm_restored":continue
            mode=r["mode"]
            last=[x for x in rr[:i] if x["stage"]=="arm_restored"]
            # Adjacent arm boundaries keep stock fallback from other modes separate.
            lo=max(j for j,x in enumerate(rr[:i]) if x["stage"]=="arm_restored")+1 if last else 1
            arm=rr[lo:i]
            lookup={r["stage"]:r for r in arm}
            assert len(arm)==7 and set(lookup)=={"before_A","train_A","after_A","train_B","after_B","fallback_stock","fallback_no_grant"}
            assert all(x["mode"]==mode for x in arm if x["stage"]!="fallback_stock")
            a,b=(lookup[k] for k in ("fallback_stock","fallback_no_grant"))
            fallback_rows_exact=a["report"]["rows"]==b["report"]["rows"]
            fallback_poles_exact=all(x["input_sha"]==x["output_sha"]==y["input_sha"]==y["output_sha"] for x,y in zip(a["route_records"],b["route_records"])) and len(a["route_records"])==len(b["route_records"])==1
            evals={}
            for st in ("before_A","after_A","after_B","fallback_stock","fallback_no_grant"):
                x=lookup[st]["report"]
                assert x["observed_rollout_receipts_verified"] and x["registered_vocab_count"]==50257
                evals[st]={k:x[k] for k in ("case_count","completed_correct","content_exact","empty","physical_ticks","learned_eos")}
                evals[st]["finish_reasons"]=dict(Counter(c["finish_reason"] for c in x["rows"]))
                evals[st]["families"]={}
                for c in x["rows"]:
                    f=c["family_id"];d=evals[st]["families"].setdefault(f,dict(cases=0,content_exact=0,completed_correct=0))
                    d["cases"]+=1;d["content_exact"]+=c["content_exact"];d["completed_correct"]+=c["completed_correct"]
            train={}
            for st in ("train_A","train_B"):
                x=lookup[st]
                train[st]=dict(ticks=x["ticks"],updates=sum(t["spiking_token_updates"] for t in x["training"]),
                    eventless=sum(t["spiking_eventless_tokens"] for t in x["training"]),
                    tokens_trained=sum(t["tokens_trained"] for t in x["training"]),
                    response_tokens_trained=sum(t["response_tokens_trained"] for t in x["training"]),
                    eos_targets_trained=sum(t["eos_targets_trained"] for t in x["training"]),
                    changed_readout=x["initial_W"]!=x["final_W"],chemistry=x["chemistry"],
                    applied_delta=sum(t["spiking_readout_applied_delta_norm_sum"] for t in x["training"]),
                    routes=dict(Counter(t["status"] for t in x["routes"])))
            routes=Counter(t["status"] for x in arm for t in x.get("route_records",x.get("routes",[])))
            modes.append(dict(mode=mode,train=train,eval=evals,route_counts=dict(routes),
                owner_rollback_exact=r["owner"]==start["owner_sha"],
                fallback_exact=fallback_rows_exact and fallback_poles_exact and a["owner_sha"]==b["owner_sha"],
                fallback_rows_exact=fallback_rows_exact,fallback_poles_exact=fallback_poles_exact))
        result.append(dict(seed=seed,device=start["device"],torch=start["torch"],cuda_name=start["cuda_name"],
            vocab=start["vocab"],runtime=start["native_runtime"],source_sha=start["source_sha"],
            typing=dict(typing),seconds=complete[0]["seconds"],training_ticks=complete[0]["training_ticks"],
            peak_rss_kib=complete[0]["peak_rss_kib"],modes=modes))
    return dict(raw_sha256=sha256(raw).hexdigest(),artifact_sha256=sha256(data).hexdigest(),
                raw_bytes=len(raw),row_count=len(rows),seeds=result,release_permitted=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw");a=p.parse_args()
    print(json.dumps(summarize(a.raw),sort_keys=True,indent=2,allow_nan=False))
