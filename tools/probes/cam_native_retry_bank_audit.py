"""Audit actual TRAIN scope alignment, unchanged nonretry credit, matched native held trials."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from tools.probes.cam_native_retry_phase_audit import audit as audit_native

ARMS=("none_fixed","learned_phase_aligned","eligible_phase_aligned")

def audit(raw):
    results=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==24
        train=set(f["train_keys"]);held=set(f["held_keys"]);assert train.isdisjoint(held)
        assert len(f["strict_checked"])==3*len(train)
        checked={(r["key"],r["world"]):r for r in f["strict_checked"]}
        captured={(r["key"],r["world"]):r for r in f["strict_retries"]}
        W0=np.asarray(f["start_projector"],np.float64)
        actual_fit_rollouts=0;actual_fit_ticks=0;actual_fit_frames=0
        for r in f["arms"]["original"]["fit"]+f["strict_checked"]+f["strict_retries"]:
            assert r["key"] in train
            actual_fit_rollouts+=1;actual_fit_ticks+=4+r["free"]["physical_ticks"]
            if r["conditional"]:actual_fit_ticks+=r["conditional"][-1]["ticks"][-1]-r["warm"][-1]["tick"]
            actual_fit_frames+=sum(len(o["ticks"]) for o in r["observed"])
            for o in r["observed"]+r["conditional"]:
                if o["eventful"]:assert np.max(np.abs(np.asarray(o["feature"])@W0-o["logits"]))<2e-5
        eligible=set()
        for (j,w),r in checked.items():
            assert j in train and w in ("strict_A","strict_B","strict_pending") and r["bucket_mode"]=="native" and not r["retry"] and not r["conditional"]
            assert r["token_events"]==(w!="strict_pending") and r["recovery_windows"]==1
            cue=r["cues"][0]
            is_eligible=(r["decision"]["status"]==cue["scope_status"]=="known" and bool(r["decision"]["allowed_ids"]) and not cue["supported"]
                and cue["state"] in ("pending","searched_miss") and ((cue["state"]=="pending")==(cue["gate_attempts"]==0)==(cue["actual_direct_calls_at_cue"]==0)))
            if is_eligible:eligible.add((j,w.replace("strict_","strict_retry_")))
        assert set(captured)==eligible
        for (j,w),r in captured.items():
            a=checked[j,w.replace("strict_retry_","strict_")]
            assert r["bucket_mode"]=="native" and r["target"]==f["retry_id"] and r["retry"] and r["expected"]==a["expected"]
            assert r["warm"]==a["warm"] and r["decision"]==a["decision"] and r["cues"][0]==a["cues"][0]
            assert r["observed"][0]["feature_sha256"]==a["observed"][0]["feature_sha256"]==r["conditional"][0]["feature_sha256"]
            assert r["conditional"][0]["prefix"]==[] and r["conditional"][1]["prefix"]==[f["retry_id"]]
        base=f["arms"]["original"];aligned=f["arms"]["aligned"]
        m0={(r["key"],r["world"]):r for r in base["fit"]};m1={(r["key"],r["world"]):r for r in aligned["fit"]}
        assert len(m0)==len(base["fit"]) and len(m1)==len(aligned["fit"])
        assert [r for r in base["fit"] if not r["retry"]]==[r for r in aligned["fit"] if not r["retry"]]
        assert base["protected"]==aligned["protected"]
        budget=sum(p==0 and m0[j,w]["retry"] for j,w,p in base["selected"])
        picked=[(r["key"],r["world"]) for r in aligned["fit"] if r["retry"]]
        assert budget==f["budget"] and len(picked)<=budget and picked==[tuple(x) for x in f["chosen"]]
        features=set();states={"pending":0,"searched_miss":0}
        native_count=0;native_searched=0
        for key in picked:
            r=m1[key];assert r==(captured[key] if key in captured else m0[key])
            assert r["retry"] and r["expected"] is not None and r["target"]==f["retry_id"] and all(o["eventful"] for o in r["conditional"])
            feature=tuple(o["feature_sha256"] for o in r["conditional"])
            assert feature not in features;features.add(feature)
            states[r["cues"][0]["state"]]+=1
            if key in captured:native_count+=1;native_searched+=r["cues"][0]["state"]=="searched_miss"
        if base["selected"] and aligned["selected"]:
            assert [x for x in base["selected"] if not m0[x[0],x[1]]["retry"]]==[x for x in aligned["selected"] if not m1[x[0],x[1]]["retry"]]
            assert len(aligned["selected"])<=len(base["selected"])<=32
        # Independently verify the full native physical trajectory and
        # local full-vocab certificate per W-only arm. Shared fit captures
        # are references here, not duplicated physical acquisition.
        summaries={}
        for name,arm in f["arms"].items():
            one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored")}
            one.update(arm)
            summaries[name]=audit_native({"fixtures":[one]},arm_names=ARMS)[0]
        for a,b in zip(base["rows"],aligned["rows"],strict=True):
            assert (a["key"],a["world"],a["expected"],a["target"])==(b["key"],b["world"],b["expected"],b["target"])
            x=a["arms"]["none_fixed"]["first"];y=b["arms"]["none_fixed"]["first"]
            assert x["warm"]==y["warm"] and x["cues"][0]==y["cues"][0] and x["decision"]==y["decision"]
        results.append(dict(seed=f["seed"],budget=budget,picked=picked,native_count=native_count,native_searched=native_searched,states=states,
                            actual_fit_rollouts=actual_fit_rollouts,actual_fit_ticks=actual_fit_ticks,actual_fit_frames=actual_fit_frames,arms=summaries))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_RETRY_BANK_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["native_count"],r["native_searched"],r["states"],[(k, None if a["certificate"] is None else a["certificate"]["status"],[(m,s["known_supported_exact"],s["invalid_halt"],s["actual_retry"],s["missed_action"]) for m,s in a["arms"].items()]) for k,a in r["arms"].items()])
if __name__=="__main__":main()
