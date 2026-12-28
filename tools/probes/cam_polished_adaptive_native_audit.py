"""Audit matched native transfer and every detached reserve-aware radius proof."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner
from tools.probes.cam_sparse_terminal_margin_audit import _floors,_dual,_scan,_native,_check_selected_round
from ziwago.organism.trainer_handoff import data_sha256
ARMS=("none_fixed","learned_phase_aligned","eligible_phase_aligned")

def audit_detached_trial(W,X,Y,T,eos,row):
    r=row["receipt"];assert r["actual_projector_writes"]==r["physical_ticks"]==0 and not r["native_owner_installed"] and not r["release_permitted"]
    assert row["radius"]==r["radius"]
    floors0,orig,native,nt0=_floors(W,T,eos,r["terminal_fraction"],r["margin"],7)
    floors=np.asarray(r["terminal_required_margins"],np.float64)
    assert np.max(np.abs(floors0-floors))<2e-5 and np.max(np.abs(orig-r["terminal_original_margins"]))<1e-7
    assert np.max(np.abs(native-r["native_original_terminal_margins"]))<2e-5
    assert r["total_constraints"]==(len(X)+len(T))*(W.shape[1]-1)+2*len(T)*W.shape[1]
    bounds=[]
    for i,d in enumerate(r["rounds"]):
        if d["warm_started"]:
            assert i>0 and d["initial_simplex_weights"]==r["rounds"][i-1]["simplex_weights"]
            assert any(q["admitted"] for q in r["rounds"][:i])
        else:assert not d["initial_simplex_weights"]
        ub,_,_=_dual(W,X,Y,T,eos,floors,r,d);bounds.append(ub)
        assert d["scan"]["checked_fit_rivals"]==len(X)*(W.shape[1]-1)
        assert d["scan"]["checked_terminal_rivals"]==len(T)*(W.shape[1]-1)
        assert d["scan"]["checked_signed_terminal_drift"]==2*len(T)*W.shape[1]
    C=W.copy();status=r["status"]
    if status=="certified_feasible":
        _check_selected_round(r)
        cols=row["changed_columns"];patch=np.asarray(row["candidate_patch"],np.float32)
        assert cols==sorted(set(cols)) and all(0<=j<W.shape[1] for j in cols) and patch.shape==(len(W),len(cols))
        C[:,cols]=patch;assert data_sha256(torch.from_numpy(C))==row["candidate_sha256"]
    elif status=="already_satisfied":
        assert not r["rounds"] and row["candidate_sha256"] is None
    else:
        assert status in ("certified_infeasible","unresolved_no_candidate") and row["candidate_sha256"] is None
        assert not any(d["admitted"] for d in r["rounds"])
        _,cols,norm=_dual(W,X,Y,T,eos,floors,r,r["rounds"][-1])
        if norm>1e-14:
            for j,g in cols.items():C[:,j]=(W[:,j].astype(np.float64)+g*r["radius"]*(1-1e-6)/norm).astype(np.float32)
        if status=="certified_infeasible":assert min(bounds)<0 and r["dual"]["dual_upper"]<-1e-5
    scan=_scan(W,C,X,Y,T,eos,floors,nt0,r,block=7)
    for n in ("raw_lower","rounded_primal_lower","native_fp32_primal_lower","rounded_candidate_norm","protected_terminal_max_logit_drift","native_fp32_terminal_max_logit_drift"):
        assert abs(scan[n]-r["scan"][n])<2e-5*max(1.,abs(scan[n]))
    if status=="certified_feasible":
        strict_scan=scan if not np.any(floors0>floors) else _scan(W,C,X,Y,T,eos,np.maximum(floors0,floors),nt0,r,block=7)
        assert min(strict_scan["rounded_primal_lower"],strict_scan["native_fp32_primal_lower"])>=1e-6
        assert strict_scan["rounded_candidate_norm"]<=r["radius"] and max(strict_scan["protected_terminal_max_logit_drift"],strict_scan["native_fp32_terminal_max_logit_drift"])<=r["terminal_drift_cap"]
    return scan

def audit(raw):
    results=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==24 and set(f["train_keys"]).isdisjoint(f["held_keys"])
        base=f["arms"]["first_feasible"];pol=f["arms"]["polished"];adaptive=f["arms"]["adaptive"]
        assert all(base["fit"]==a["fit"] and base["selected"]==a["selected"] and base["protected"]==a["protected"] for a in (pol,adaptive))
        summaries={}
        for name,arm in f["arms"].items():
            one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored")}
            one.update(arm);summaries[name]=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=audit_sparse_owner)[0]
            for a,b in zip(base["rows"],arm["rows"],strict=True):
                assert (a["key"],a["world"],a["expected"],a["target"])==(b["key"],b["world"],b["expected"],b["target"])
                x=a["arms"]["none_fixed"]["first"];y=b["arms"]["none_fixed"]["first"]
                assert x["warm"]==y["warm"] and x["cues"][0]==y["cues"][0] and x["decision"]==y["decision"]
        q=f["adaptive_qualification"];bracket=None
        if q is not None:
            W=np.asarray(f["start_projector"],np.float32);fit={(r["key"],r["world"]):r for r in base["fit"]};v=base["fit"][0]["observed"][0]["vocab"]
            X=np.asarray([fit[j,w]["conditional"][p]["feature"] for j,w,p in base["selected"]],np.float32)
            Y=np.asarray([v.index(fit[j,w]["target"] if p==0 else f["eos_id"]) for j,w,p in base["selected"]],np.int64)
            T=np.asarray([fit[j,w]["conditional"][p]["feature"] for j,w,p in base["protected"]],np.float32);eos=v.index(f["eos_id"])
            assert q["actual_projector_writes"]==q["physical_ticks"]==0 and not q["release_permitted"]
            assert q["bank_sha256"]==data_sha256([torch.from_numpy(a) for a in (X,Y,T)]) and q["input_projector_sha256"]==data_sha256(torch.from_numpy(W))
            assert q["reference"]==pol["update"]["detached_solver"]
            b=base["update"]["detached_solver"];ref=q["reference"]
            if b["status"]=="certified_feasible":
                assert ref["status"]=="certified_feasible"
                i=ref["first_admitted_round"];assert i==b["first_admitted_round"]
                # Before first witness, including exact last original simplex,
                # polishing does not change original trajectory.
                assert ref["rounds"][:i+1]==b["rounds"][:i+1]
                sb=min(b["scan"]["rounded_primal_lower"],b["scan"]["native_fp32_primal_lower"])
                sr=min(ref["scan"]["rounded_primal_lower"],ref["scan"]["native_fp32_primal_lower"])
                assert sr>=sb
            if q["status"]=="certified_target_feasible":
                ref_slack=min(ref["scan"]["rounded_primal_lower"],ref["scan"]["native_fp32_primal_lower"])
                target=min(ref_slack,max(q["absolute_slack_reserve"],q["retained_slack_fraction"]*ref_slack));assert target==q["target_slack"]
                assert len(q["trials"])<=q["attempt_budget"]==6 and q["trials"][0]["receipt"]==ref
                low=0.;high=None;tested=[];classified=[]
                for idx,row in enumerate(q["trials"]):
                    radius=row["radius"]
                    if idx==0:assert radius==2.
                    elif idx==1:assert radius==q["starting_radius"]
                    else:
                        points=sorted({low,high}|{r for r in tested if low<r<high})
                        x,y=max(zip(points,points[1:]),key=lambda p:(p[1]-p[0],-p[0]))
                        assert radius==(x+y)/2
                    scan=audit_detached_trial(W,X,Y,T,eos,row)
                    r=row["receipt"];s=min(r["scan"]["rounded_primal_lower"],r["scan"]["native_fp32_primal_lower"])
                    upper=r.get("best_dual_upper",r.get("dual",{}).get("dual_upper"))
                    if r["status"]=="certified_feasible" and s>=target:kind="target_feasible";high=min(radius,high) if high is not None else radius
                    elif r["status"]!="already_satisfied" and upper is not None and upper<target-1e-5:kind="target_infeasible";low=max(low,radius)
                    else:kind="unresolved"
                    assert row["classification"]==kind
                    assert high is not None and low<high
                    tested.append(radius);classified.append(kind)
                assert q["certified_lower"]==low and q["certified_upper"]==q["selected_radius"]==high
                i=q["selected_index"];assert q["trials"][i]["radius"]==high and q["trials"][i]["classification"]=="target_feasible"
                assert adaptive["update"]["projector_after_sha256"]==q["trials"][i]["candidate_sha256"]
                assert adaptive["update"]["detached_solver"]==q["trials"][i]["receipt"]
                bracket=dict(lower=low,upper=high,target=target,attempts=list(zip(tested,classified,strict=True)))
            else:assert adaptive["update"] is None and not q["trials"]
        results.append(dict(seed=f["seed"],fit_rollouts=summaries["first_feasible"]["fit_rollouts"],fit_ticks=summaries["first_feasible"]["fit_ticks"],fit_frames=summaries["first_feasible"]["fit_frames"],arms=summaries,bracket=bracket))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_POLISHED_ADAPTIVE_TRANSFER_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["bracket"],[(k,None if a["certificate"] is None else a["certificate"]["status"],[(m,s["known_supported_exact"],s["invalid_halt"],s["actual_retry"],s["missed_action"]) for m,s in a["arms"].items()]) for k,a in r["arms"].items()])
if __name__=="__main__":main()
