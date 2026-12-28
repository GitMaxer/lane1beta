"""Audit preserved full original bank, additional actual strict action pairs,
matched native physical held experiments and independently checked sparse W."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner
from tools.probes.cam_action_augmentation_selection import select_augmentation
ARMS=("none_fixed","learned_phase_aligned","eligible_phase_aligned")

def audit(raw):
    results=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==24
        train=set(f["train_keys"]);held=set(f["held_keys"]);assert train.isdisjoint(held)
        assert len(f["strict_checked"])==3*len(train)==len(f["strict_invalid"])
        checked={(r["key"],r["world"]):r for r in f["strict_checked"]}
        captured={(r["key"],r["world"]):r for r in f["strict_retries"]}
        invalid={(r["key"],r["world"]):r for r in f["strict_invalid"]}
        W0=np.asarray(f["start_projector"],np.float64)
        actual_fit_rollouts=0;actual_fit_ticks=0;actual_fit_frames=0
        base=f["arms"]["original"]
        for r in base["fit"]+f["strict_checked"]+f["strict_retries"]+f["strict_invalid"]:
            assert r["key"] in train
            actual_fit_rollouts+=1;actual_fit_ticks+=4+r["free"]["physical_ticks"]
            if r["conditional"]:actual_fit_ticks+=r["conditional"][-1]["ticks"][-1]-r["warm"][-1]["tick"]
            actual_fit_frames+=sum(len(o["ticks"]) for o in r["observed"])
            for o in r["observed"]+r["conditional"]:
                if o["eventful"]:assert np.max(np.abs(np.asarray(o["feature"])@W0-o["logits"]))<2e-5
        eligible=set()
        for (j,w),r in checked.items():
            assert w in ("strict_A","strict_B","strict_pending") and r["bucket_mode"]=="native" and not r["retry"] and not r["conditional"]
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
        for (j,w),r in invalid.items():
            assert w in ("strict_invalid_conflict","strict_invalid_unknown","strict_invalid_future")
            assert r["decision"]["status"]==r["cues"][0]["scope_status"]==r["cues"][0]["state"]==("conflict" if w.endswith("conflict") else "unknown")
            assert r["known_at"]==0 if w.endswith("future") else r["known_at"]==f["train_ticks"]
            assert not r["decision"]["allowed_ids"] and not r["cues"][0]["supported"] and r["expected"] is None
            assert not r["retry"] and r["label"]=="halt" and r["target"]==f["halt_id"] and r["bucket_mode"]=="native" and r["recovery_windows"]==1
            assert r["conditional"][0]["prefix"]==[] and r["conditional"][1]["prefix"]==[f["halt_id"]]
        if base["selected"]:
            rp,ap=select_augmentation(base["fit"],base["selected"],f["strict_retries"],f["strict_invalid"],train_keys=tuple(f["train_keys"]))
        else:rp=[];ap=[]
        assert [tuple(x) for x in f["retry_picked"]]==[(r["key"],r["world"]) for r in rp]
        assert [tuple(x) for x in f["all_picked"]]==[(r["key"],r["world"]) for r in ap]
        assert ap[:len(rp)]==rp and len(rp)<=4 and len(ap)<=8
        summaries={}
        for name,arm in f["arms"].items():
            extra={"original":[],"retry_augmented":rp,"all_augmented":ap}[name]
            assert arm["fit"]==base["fit"]+extra and arm["protected"]==base["protected"]
            assert [tuple(x) for x in arm["selected"]]==[tuple(x) for x in base["selected"]]+[(r["key"],r["world"],p) for r in extra for p in (0,1)]
            assert len(arm["selected"])<=48
            if arm["update"] is not None:
                d=arm["update"]["detached_solver"]
                assert d["fit_rows"]==len(arm["selected"]) and d["fit_cap"]==(48 if extra else 32)
                assert d["radius"]==2. and d["margin"]==.15 and d["terminal_fraction"]==.5 and d["terminal_drift_cap"]==1.5
            one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored")}
            one.update(arm)
            summaries[name]=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=audit_sparse_owner)[0]
            for a,b in zip(base["rows"],arm["rows"],strict=True):
                assert (a["key"],a["world"],a["expected"],a["target"])==(b["key"],b["world"],b["expected"],b["target"])
                x=a["arms"]["none_fixed"]["first"];y=b["arms"]["none_fixed"]["first"]
                assert x["warm"]==y["warm"] and x["cues"][0]==y["cues"][0] and x["decision"]==y["decision"]
        results.append(dict(seed=f["seed"],retry_picked=f["retry_picked"],all_picked=f["all_picked"],base_rows=len(base["selected"]),
                            actual_fit_rollouts=actual_fit_rollouts,actual_fit_ticks=actual_fit_ticks,actual_fit_frames=actual_fit_frames,arms=summaries))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_ACTION_BANK_AUGMENTATION_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["retry_picked"],r["all_picked"],[(k,None if a["certificate"] is None else a["certificate"]["status"],[(m,s["known_supported_exact"],s["invalid_halt"],s["actual_retry"],s["missed_action"]) for m,s in a["arms"].items()]) for k,a in r["arms"].items()])
if __name__=="__main__":main()
