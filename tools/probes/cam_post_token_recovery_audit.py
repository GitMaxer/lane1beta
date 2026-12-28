"""Independent native fixed-W, post-token continuation and raw-action audit."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner,ARMS
from tools.probes.cam_terminal_capture_recovery_audit import audit_delivery,expected_admission,summarize_cost

CAPS=(1,2,4)

def audit_train(f,*,answer_worlds=("A","B")):
    train=f["train_attempts"];base=train[0]["fit"];assert train and train[0]["cap"]==0
    eligible=[i for i,b in enumerate(base) if b["conditional"][0]["eventful"] and not b["conditional"][1]["eventful"]]
    for b in base:
        assert b["recovery_windows"]==b["terminal_recovery_windows"]==0
        for o in b["conditional"]:audit_delivery(o,0)
    captures=list(base);chosen=None;receipts=[]
    if not eligible:assert len(train)==1
    assert [a["cap"] for a in train]==[0,1,2][:len(train)]
    for a in train:
        cap=a["cap"];assert chosen is None and [x["index"] for x in a["recoveries"]]==(eligible if cap else [])
        fit=list(base);adopted=0
        for x in a["recoveries"]:
            b=base[x["index"]];r=x["row"];captures.append(r)
            for k in ("key","world","prompt","expected","label","target","retry","valid_at","known_at","bucket_mode","token_events","warm","decision","free","observed","cues"):assert b[k]==r[k]
            assert b["conditional"][0]==r["conditional"][0]
            audit_delivery(r["conditional"][0],0);o=r["conditional"][1];old=b["conditional"][1];w=audit_delivery(o,cap)
            n=w["first_ticks"];prefix=len(old["ticks"])==n and old["ticks"]==o["ticks"][:n] and old["source_frame_sha256"]==o["source_frame_sha256"][:n]
            adopt=bool(prefix and w["direct"] and o["eventful"])
            assert x["receipt"]==dict(primary_prefix_exact=prefix,direct_recovery=w["direct"],adopted=adopt,status="direct_adopted" if adopt else "nonidentical_primary" if not prefix else "no_direct_recovery")
            if adopt:fit[x["index"]]=r;adopted+=1
        assert fit==a["fit"]
        admission,selected,protected=expected_admission(f,fit,answer_worlds=answer_worlds)
        assert a["admission"]==admission and a["selected"]==selected and a["protected"]==protected
        u=a["update"];assert bool(u)==bool(selected and protected)
        cert=None
        if u is not None:
            rows={(r["key"],r["world"]):r for r in fit};vocab=fit[0]["observed"][0]["vocab"]
            X=np.asarray([rows[j,w]["conditional"][p]["feature"] for j,w,p in selected],np.float64)
            Y=np.asarray([vocab.index(rows[j,w]["target"] if p==0 else f["eos_id"]) for j,w,p in selected])
            T=np.asarray([rows[j,w]["conditional"][p]["feature"] for j,w,p in protected],np.float64)
            good=u["status"] in ("certified_feasible","already_satisfied")
            if good:chosen=cap
            W1=f["projector"] if good else f["start_projector"]
            cert=audit_sparse_owner(f["start_projector"],W1,X,Y,T,vocab.index(f["eos_id"]),u,
                        expected_terminal_logits=[rows[j,w]["conditional"][p]["logits"] for j,w,p in protected])
        receipts.append(dict(cap=cap,adopted=adopted,admission=admission,certificate=cert))
    assert f["chosen_train_cap"]==chosen
    if chosen is None:assert f["projector"]==f["start_projector"]
    return dict(chosen=chosen,eligible_silent=len(eligible),attempts=receipts,actual_capture=summarize_cost(captures))

def audit_stage(stage,post_cap,eos):
    free=stage["free"];budget=free["post_token_budget"];raw=free["raw_decisions"];r=free["recovery"]
    assert len(budget)==len(raw)==len(stage["cues"]) and 1<=len(raw)<=3
    assert set(r)=={"enabled","executed","extra_windows_per_silent_token_cap","extra_windows_used","extra_ticks_used","policy","first_position_cap","post_token_cap","total_extra_window_cap"}
    assert r["enabled"] is True and r["policy"]=="post_token_budgeted" and r["first_position_cap"]==1 and r["post_token_cap"]==post_cap and r["total_extra_window_cap"]==5
    assert r["extra_windows_per_silent_token_cap"]==post_cap
    prefix=[];used=ticks=0
    for i,(b,x) in enumerate(zip(budget,raw,strict=True)):
        assert b["position"]==x["position"]==i and b["prefix"]==x["prefix"]==prefix and eos not in prefix
        cap=min(1 if i==0 else post_cap,5-used)
        assert b["cap"]==cap and b["used_before"]==used and b["eventful"] is x["eventful"] and b["argmax"]==x["argmax"]
        assert b["frame_sha256"]==x["frame_sha256"] and x["ticks"]==list(range(b["tick_before"]+1,b["tick_after"]+1))
        if b["theta_mode"]=="token":assert b["theta_after"]==b["theta_before"]+1
        o=dict(ticks=x["ticks"],eventful=x["eventful"],delivery=x["delivery"],source_frame_sha256=x["frame_sha256"],
               recovery_cap=cap,extra_windows=b["extra_windows"],extra_ticks=b["extra_ticks"])
        actual=audit_delivery(o,cap)
        used+=actual["extra_windows"];ticks+=actual["extra_ticks"]
        assert used==b["used_after"] and used<=5
        if x["eventful"]:prefix.append(x["selected"])
        else:assert x["selected"] is None and i==len(raw)-1
    assert r["extra_windows_used"]==used and r["extra_ticks_used"]==ticks and r["executed"] is bool(used)
    assert free["decision_ids"]==prefix
    return used,ticks

def compare_stage(base,new,eos):
    """Match actual same-prefix frames and logits until the first silence."""
    assert base["warm"]==new["warm"] and base["decision"]==new["decision"] and base["anchor_before"]==new["anchor_before"]
    a,b=base["free"]["raw_decisions"],new["free"]["raw_decisions"];matched=0;silence=[]
    for i,(x,y) in enumerate(zip(a,b,strict=False)):
        assert x["position"]==y["position"] and x["prefix"]==y["prefix"] and x["query_sha256"]==y["query_sha256"]
        assert base["cues"][i]==new["cues"][i]
        if x["eventful"]:
            assert x==y,"Already-eventful distribution changed"
            assert base["free"]["post_token_budget"][i]["theta_after"]==new["free"]["post_token_budget"][i]["theta_after"]
            matched+=1
        else:
            assert x["ticks"]==y["ticks"][:len(x["ticks"])] and x["frame_sha256"]==y["frame_sha256"][:len(x["frame_sha256"])]
            assert base["free"]["post_token_budget"][i]["theta_after"]==new["free"]["post_token_budget"][i]["theta_after"]
            if y["eventful"]:kind="fresh_eos" if y["argmax"]==eos else "fresh_non_eos"
            else:kind=y["delivery"]["stage"]
            silence.append(dict(position=i,prefix=x["prefix"],before_stage=x["delivery"]["stage"],after=kind))
            break
    if not silence:assert len(a)==len(b) and base["free"]["decision_ids"]==new["free"]["decision_ids"]
    return matched,silence

def audit_prior_reference(f):
    ref=f["prior_reference"]
    if ref is None:return
    references={1283:"cap0",1463:"cap1",1471:"cap0"}
    assert f["seed"] in references and ref["cap"]==references[f["seed"]]
    path=Path(__file__).resolve().parents[2]/"docs/archive/cam_phase115_terminal_capture_repeat_2026-12-28.json.gz"
    buf=gzip.decompress(path.read_bytes());assert hashlib.sha256(buf).hexdigest()==ref["sha256"]
    old=next(x for x in json.loads(buf)["fixtures"] if x["seed"]==f["seed"])
    prior=old["arms"][ref["cap"]]
    assert ref["same_projector"] is ref["same_reference_cap1"] is True
    assert old["start_projector"]==f["start_projector"] and prior["projector"]==f["projector"]
    for a,b in zip(f["arms"]["cap1"]["rows"],prior["rows"],strict=True):
        assert (a["key"],a["world"],a["expected"],a["target"])==(b["key"],b["world"],b["expected"],b["target"])
        for name in ARMS:
            x,y=a["arms"][name],b["arms"][name]
            assert x["disposition"]==y["disposition"] and x["outcome"]==y["outcome"] and x["physical_ticks"]==y["physical_ticks"]
            for stage in ("first","second"):
                q,r=x[stage],y[stage]
                if q is None:assert r is None;continue
                assert q["warm"]==r["warm"] and q["decision"]==r["decision"] and q["cues"]==r["cues"]
                fa,fb=q["free"],r["free"]
                for k in ("decision_ids","surface_ids","observed_output","finish_reason","learned_eos","eventless_decisions","physical_ticks"):
                    assert fa[k]==fb[k]
                for u,v in zip(fa["raw_decisions"],fb["raw_decisions"],strict=True):
                    assert {k:z for k,z in u.items() if k!="frame_sha256"}==v
                for k in ("extra_ticks_used","extra_windows_used"):assert fa["recovery"][k]==fb["recovery"][k]


def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_FIXED_W_POST_TOKEN_RECOVERY" and not raw["G3_tested"] and not raw["release_permitted"]
    rows=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["geometry"]==[4,256,2] and set(f["arms"])=={f"cap{n}" for n in CAPS}
        train=audit_train(f);audit_prior_reference(f);selected=f["train_attempts"][-1]
        arms={}
        for cap in CAPS:
            a=f["arms"][f"cap{cap}"];assert a["post_cap"]==cap and a["total_cap"]==5
            costs=0;extra_ticks=0
            for r in a["rows"]:
                for y in r["arms"].values():
                    for stage in (y["first"],y["second"]):
                        if stage is not None:
                            u,t=audit_stage(stage,cap,f["eos_id"]);costs+=u;extra_ticks+=t
            one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored","anchor","projector")}
            one.update({k:selected[k] for k in ("fit","admission","selected","protected","update")});one["rows"]=a["rows"]
            native=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=audit_sparse_owner)[0]
            arms[f"cap{cap}"]=dict(native=native,extra_windows=costs,extra_ticks=extra_ticks)
        comparisons={}
        for low,high in ((1,2),(1,4),(2,4)):
            counts={name:dict(matched_eventful=0,silence=[],new_retry=0,removed_retry=0) for name in ARMS}
            for a,b in zip(f["arms"][f"cap{low}"]["rows"],f["arms"][f"cap{high}"]["rows"],strict=True):
                assert (a["key"],a["world"],a["expected"],a["target"])==(b["key"],b["world"],b["expected"],b["target"])
                for name in ARMS:
                    x,y=a["arms"][name],b["arms"][name];c=counts[name]
                    n,s=compare_stage(x["first"],y["first"],f["eos_id"]);c["matched_eventful"]+=n
                    c["silence"].extend(dict(key=a["key"],world=a["world"],stage="first",**v) for v in s)
                    if x["second"] and y["second"]:
                        n,s=compare_stage(x["second"],y["second"],f["eos_id"]);c["matched_eventful"]+=n
                        c["silence"].extend(dict(key=a["key"],world=a["world"],stage="second",**v) for v in s)
                    c["new_retry"]+=int(x["second"] is None and y["second"] is not None)
                    c["removed_retry"]+=int(x["second"] is not None and y["second"] is None)
            comparisons[f"{low}_to_{high}"]=counts
        rows.append(dict(seed=f["seed"],fixture_variant=f["fixture_variant"],train=train,projector_sha256=f["projector_sha256"],prior_reference=f["prior_reference"],arms=arms,comparisons=comparisons))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_FIXED_W_POST_TOKEN_RECOVERY_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["train"]["chosen"],[(m,a["native"]["arms"]["learned_phase_aligned"]["known_supported_exact"],a["native"]["arms"]["learned_phase_aligned"]["invalid_halt"],a["native"]["arms"]["learned_phase_aligned"]["physical_ticks"]) for m,a in r["arms"].items()],flush=True)
if __name__=="__main__":main()
