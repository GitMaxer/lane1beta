"""Independent actual selective TRAIN terminal recovery + certificate audit."""
import argparse,gzip,hashlib,json
from pathlib import Path
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner,ARMS

CAPS=(0,1,2,4)
FRAME_KEYS=("source_spikes","raw_proposals","final_fresh","final_recurrent","recurrent_over_raw","final_silent","destination_cells")

def audit_delivery(o,cap):
    """Check physical frame conservation and native recovery-window boundaries."""
    d=o["delivery"];frames=d["frames"];dwell=d["dwell"];ticks=o["ticks"]
    assert o["recovery_cap"]==cap and ticks and ticks==list(range(ticks[0],ticks[-1]+1))
    assert ticks==[f["tick_id"] for f in frames] and len(o["source_frame_sha256"])==len(frames)
    assert all(type(x) is str and len(x)==64 for x in o["source_frame_sha256"])
    sums={k:0 for k in FRAME_KEYS}
    for f in frames:
        assert all(type(f[k]) is int and f[k]>=0 for k in FRAME_KEYS)
        assert f["destination_cells"]==256
        assert f["final_fresh"]+f["final_recurrent"]+f["final_silent"]==f["destination_cells"]
        assert f["final_fresh"]+f["recurrent_over_raw"]==f["raw_proposals"]
        for k in FRAME_KEYS:sums[k]+=f[k]
    assert sums==d["totals"] and bool(sums["final_fresh"]) is d["eventful"] is o["eventful"]
    first=next((f["tick_id"] for f in frames if f["final_fresh"]),None)
    assert d["first_fresh_tick"]==first
    expected_stage=("fresh_delivery" if o["eventful"] else "no_cortical_spikes" if not sums["source_spikes"] else
                    "no_raw_mesh_proposal" if not sums["raw_proposals"] else "recurrent_competition_without_fresh_winner")
    assert d["stage"]==expected_stage
    windows=dwell.get("recovery_windows")
    if not cap:
        assert not windows and o["extra_windows"]==o["extra_ticks"]==0 and dwell.get("recovery_extra_windows_used",0)==0
        return dict(extra_windows=0,extra_ticks=0,direct=False,first_ticks=len(frames))
    assert isinstance(windows,list) and 1<=len(windows)<=cap+1
    offset=0;events=[]
    for i,w in enumerate(windows):
        assert set(w)=={"window","actual_ticks","final_zonal_event"} and w["window"]==i
        n=w["actual_ticks"];assert type(n) is int and n>0 and offset+n<=len(frames)
        actual=any(f["final_fresh"] for f in frames[offset:offset+n]);offset+=n
        assert w["final_zonal_event"] is actual
        assert not actual or i==len(windows)-1
        events.append(actual)
    assert offset==len(frames) and dwell["recovery_total_ticks"]==offset
    assert o["extra_windows"]==dwell["recovery_extra_windows_used"]==len(windows)-1
    assert o["extra_ticks"]==offset-windows[0]["actual_ticks"]
    return dict(extra_windows=o["extra_windows"],extra_ticks=o["extra_ticks"],direct=not events[0] and any(events[1:]),first_ticks=windows[0]["actual_ticks"])

def expected_admission(f,fit,*,answer_worlds=("A","B")):
    """Independently reconstruct the complete unchanged admission criteria."""
    answer=[];invalid=[];retry=[];selected=[]
    def both(r):return len(r["conditional"])==2 and all(x["eventful"] for x in r["conditional"])
    for j in f["train_keys"]:
        group={r["world"]:r for r in fit if r["key"]==j}
        a=[group[w] for w in answer_worlds]
        if all(both(r) and r["cues"][0]["state"]=="supported" and r["conditional"][1]["argmax"]==f["eos_id"] for r in a):
            answer.append(j);selected.extend((j,r["world"],0) for r in a)
        b=[group[w] for w in ("conflict","unknown")]
        if all(both(r) and r["cues"][0]["state"]==r["world"] and not r["decision"]["allowed_ids"] and r["label"]=="halt" for r in b):
            invalid.append(j);selected.extend((j,r["world"],p) for r in b for p in (0,1))
        for r in group.values():
            if r["retry"] and both(r):
                assert r["cues"][0]["state"] in ("pending","searched_miss") and r["label"]=="next"
                retry.append([j,r["world"]]);selected.extend((j,r["world"],p) for p in (0,1))
    admission=dict(answer_keys=answer,refusal_keys=invalid,retry_keys=retry)
    if not answer or len(invalid)<2 or not retry:return admission,[],[]
    guard=[[r["key"],r["world"],1] for r in fit if r["world"] in answer_worlds and r["expected"] is not None
           and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==f["eos_id"]]
    return admission,[list(x) for x in selected],guard

def capture_cost(r):
    # The free and teacher captures are actual separate trajectories from one warm anchor.
    return dict(free_rollouts=1,probe_ticks=4+r["free"]["physical_ticks"]+r["conditional"][-1]["ticks"][-1]-r["warm"][-1]["tick"],
                free_frames=sum(len(o["ticks"]) for o in r["observed"]),conditional_frames=sum(len(o["ticks"]) for o in r["conditional"]))

def summarize_cost(rows):
    vals=[capture_cost(r) for r in rows]
    return {k:sum(v[k] for v in vals) for k in ("free_rollouts","probe_ticks","free_frames","conditional_frames")}

def admission_counts(fit,eos):
    return dict(rows=len(fit),eventful_first=sum(r["conditional"][0]["eventful"] for r in fit),
                eventful_terminal=sum(r["conditional"][1]["eventful"] for r in fit),
                both=sum(all(o["eventful"] for o in r["conditional"]) for r in fit),
                natural_known_eos=sum(r["world"] in ("A","B") and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==eos for r in fit))

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SELECTIVE_TERMINAL_CAPTURE_RECOVERY"
    assert not raw["G3_tested"] and not raw["release_permitted"]
    out=[]
    for f in raw["fixtures"]:
        assert f["fixture_variant"] in ("standard","alternate_labels") and f["initial_restored"]
        assert set(f["arms"])=={f"cap{n}" for n in CAPS}
        base=f["arms"]["cap0"]["fit"];assert all(r["key"] in f["train_keys"] and r["key"] not in f["held_keys"] for r in base)
        eligible=[i for i,b in enumerate(base) if b["conditional"][0]["eventful"] and not b["conditional"][1]["eventful"]]
        for b in base:
            assert b["recovery_windows"]==b["terminal_recovery_windows"]==0
            for o in b["conditional"]:audit_delivery(o,0)
        checked={};captures=list(base);low={}
        for cap in CAPS:
            a=f["arms"][f"cap{cap}"];assert a["cap"]==cap
            assert [x["index"] for x in a["attempts"]]==(eligible if cap else [])
            adopted=[];attempts=0;direct=0;nonidentical=0;extra_windows=0;extra_ticks=0;by_stage={}
            rebuilt=list(base)
            for x in a["attempts"]:
                i=x["index"];b=base[i];r=x["row"];captures.append(r);attempts+=1
                assert r["recovery_windows"]==0 and r["terminal_recovery_windows"]==cap
                for k in ("key","world","prompt","expected","label","target","retry","valid_at","known_at","bucket_mode","token_events","warm","decision","free","observed","cues"):assert b[k]==r[k]
                assert b["conditional"][0]==r["conditional"][0]
                audit_delivery(r["conditional"][0],0)
                c=r["conditional"][1];first=audit_delivery(c,cap);original=b["conditional"][1]
                n=first["first_ticks"];prefix=(n==len(original["ticks"]) and c["ticks"][:n]==original["ticks"] and c["source_frame_sha256"][:n]==original["source_frame_sha256"])
                adopt=prefix and first["direct"] and c["eventful"]
                assert x["receipt"]==dict(primary_prefix_exact=prefix,direct_recovery=first["direct"],adopted=bool(adopt),
                                           status="direct_adopted" if adopt else "nonidentical_primary" if not prefix else "no_direct_recovery")
                direct+=first["direct"];nonidentical+=int(not prefix);extra_windows+=first["extra_windows"];extra_ticks+=first["extra_ticks"]
                stage=original["delivery"]["stage"];cnt=by_stage.setdefault(stage,dict(attempts=0,adopted=0));cnt["attempts"]+=1;cnt["adopted"]+=int(adopt)
                if i in low:
                    # An earlier accepted physical trajectory stopped at its
                    # first fresh winner: enlarging cap must not alter it.
                    prev=low[i]
                    assert adopt and c["ticks"]==prev["ticks"] and c["source_frame_sha256"]==prev["source_frame_sha256"]
                    assert c["feature_sha256"]==prev["feature_sha256"] and c["logits_sha256"]==prev["logits_sha256"]
                if adopt:
                    adopted.append(i);rebuilt[i]=r;low[i]=c
            assert a["adopted"]==adopted and a["fit"]==rebuilt
            admission,selected,protected=expected_admission(f,rebuilt)
            assert a["admission"]==admission and a["selected"]==selected and a["protected"]==protected
            assert bool(a["update"])==bool(selected and protected)
            if cap and f["arms"]["cap0"]["update"] is not None:
                assert {tuple(x) for x in f["arms"]["cap0"]["selected"]}<={tuple(x) for x in selected}
                assert {tuple(x) for x in f["arms"]["cap0"]["protected"]}<={tuple(x) for x in protected}
            one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored")}
            one.update(a);native=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=audit_sparse_owner)[0]
            checked[f"cap{cap}"]=dict(native=native,admission=admission,counts=admission_counts(rebuilt,f["eos_id"]),
                 attempts=attempts,adopted=len(adopted),direct=direct,nonidentical_primary=nonidentical,extra_windows=extra_windows,extra_ticks=extra_ticks,by_silent_stage=by_stage)
        # Same actual frozen projection and owner anchor must produce exactly
        # the same independently generated held raw receipts, not only scores.
        for i,cap in enumerate(CAPS):
            a=f["arms"][f"cap{cap}"]
            for other in CAPS[:i]:
                b=f["arms"][f"cap{other}"]
                if a["projector"]==b["projector"] and a["anchor"]==b["anchor"]:
                    assert a["rows"]==b["rows"]
                if not eligible:
                    assert a["fit"]==b["fit"] and a["admission"]==b["admission"]
                    assert a["selected"]==b["selected"] and a["protected"]==b["protected"]
                    assert a["update"]==b["update"] and a["projector"]==b["projector"] and a["anchor"]==b["anchor"]
        # Independently choose the minimum qualifying TRAIN cap, never comparing held metrics.
        train_min=next((cap for cap in CAPS if checked[f"cap{cap}"]["native"]["certificate"] is not None and checked[f"cap{cap}"]["native"]["certificate"]["status"] in ("certified_feasible","already_satisfied")),None)
        from tools.probes.cam_terminal_capture_recovery_probe import minimum_train_cap
        assert minimum_train_cap(f["arms"])==train_min
        out.append(dict(seed=f["seed"],fixture_variant=f["fixture_variant"],eligible_silent=len(eligible),arms=checked,actual_capture=summarize_cost(captures),train_min_cap=train_min))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SELECTIVE_TERMINAL_CAPTURE_RECOVERY_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["eligible_silent"],r["actual_capture"],[(m,a["attempts"],a["adopted"],a["nonidentical_primary"],a["extra_ticks"],a["native"]["certificate"]["status"] if a["native"]["certificate"] else None,a["native"]["arms"]["learned_phase_aligned"]["known_supported_exact"],a["native"]["arms"]["learned_phase_aligned"]["invalid_halt"]) for m,a in r["arms"].items()],flush=True)
if __name__=="__main__":main()
