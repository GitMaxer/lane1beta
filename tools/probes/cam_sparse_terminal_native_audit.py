"""Independently verify observed native sparse W-only application and held transfer."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from tools.probes.cam_sparse_terminal_margin_audit import _floors,_dual,_scan,_native,_check_selected_round
from ziwago.organism.trainer_handoff import data_sha256

ARMS=("none_fixed","learned_phase_aligned","eligible_phase_aligned")

def audit_sparse_owner(W0,W1,X,Y,T,eos,u,*,expected_terminal_logits):
    W0=np.asarray(W0,np.float32);W1=np.asarray(W1,np.float32);X=np.asarray(X,np.float32);Y=np.asarray(Y,np.int64);T=np.asarray(T,np.float32)
    assert u["protected_exact"] and u["physical_ticks"]==u["native_learn_batch_updates"]==0 and not u["release_permitted"]
    assert u["bank_sha256"]==data_sha256([torch.from_numpy(a) for a in (X,Y,T)])
    assert u["projector_before_sha256"]==data_sha256(torch.from_numpy(W0))
    assert u["projector_after_sha256"]==data_sha256(torch.from_numpy(W1))
    r=u["detached_solver"];status=u["status"];assert status==r["status"] and r["actual_projector_writes"]==r["physical_ticks"]==0 and not r["native_owner_installed"] and not r["release_permitted"]
    assert u["actual_projector_atomic_writes"]==int(status=="certified_feasible")==int(u["native_owner_installed"])
    nt0=_native(T,W0);assert np.max(np.abs(nt0-np.asarray(expected_terminal_logits)))<2e-5
    current_floors,orig,native,nt0=_floors(W0,T,eos,r["terminal_fraction"],r["margin"],7)
    floors=np.asarray(r["terminal_required_margins"],np.float64)
    assert np.max(np.abs(current_floors-floors))<2e-5
    assert np.max(np.abs(orig-r["terminal_original_margins"]))<1e-7
    assert np.max(np.abs(native-r["native_original_terminal_margins"]))<2e-5
    n=len(X);k=len(T);v=W0.shape[1];assert r["total_constraints"]==(n+k)*(v-1)+2*k*v
    prev=0
    bounds=[]
    for ri,d in enumerate(r["rounds"]):
        if d.get("warm_started"):
            assert ri>0 and d["initial_simplex_weights"]==r["rounds"][ri-1]["simplex_weights"]
            assert any(q["admitted"] for q in r["rounds"][:ri])
        elif "initial_simplex_weights" in d:assert d["initial_simplex_weights"]==[]
        assert prev<=d["active_constraints"]<=r["configured_active_cap"] and d["iterations"]<=r["inner_budget"]
        prev=d["active_constraints"]
        ub,_,_=_dual(W0,X,Y,T,eos,floors,r,d);bounds.append(ub)
        assert d["scan"]["checked_fit_rivals"]==n*(v-1) and d["scan"]["checked_terminal_rivals"]==k*(v-1) and d["scan"]["checked_signed_terminal_drift"]==2*k*v
    C=W1
    if status=="certified_feasible":
        _check_selected_round(r)
        assert not np.array_equal(W0,W1)
    else:
        assert np.array_equal(W0,W1) and not any(d["admitted"] for d in r["rounds"])
        if r["rounds"]:
            C=W0.copy();_,cols,norm=_dual(W0,X,Y,T,eos,floors,r,r["rounds"][-1])
            if norm>1e-14:
                for j,g in cols.items():C[:,j]=(W0[:,j].astype(np.float64)+g*r["radius"]*(1-1e-6)/norm).astype(np.float32)
    scan=_scan(W0,C,X,Y,T,eos,floors,nt0,r,block=7)
    for name in ("raw_lower","rounded_primal_lower","native_fp32_primal_lower","rounded_candidate_norm","protected_terminal_max_logit_drift","native_fp32_terminal_max_logit_drift"):
        assert abs(scan[name]-r["scan"][name])<2e-5*max(1.,abs(scan[name]))
    if status=="certified_feasible":
        assert min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])>=1e-6 and scan["rounded_candidate_norm"]<=r["radius"]
        if np.any(current_floors>floors):
            current=_scan(W0,C,X,Y,T,eos,np.maximum(floors,current_floors),nt0,r,block=7)
            assert min(current["rounded_primal_lower"],current["native_fp32_primal_lower"])>=1e-6
        assert max(scan["protected_terminal_max_logit_drift"],scan["native_fp32_terminal_max_logit_drift"])<=r["terminal_drift_cap"]
    elif status=="certified_infeasible":assert min(bounds)<0 and r["dual"]["dual_upper"]<-1e-5
    elif status=="already_satisfied":assert min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])>=0
    else:assert status=="unresolved_no_candidate"
    return dict(status=status,writes=u["actual_projector_atomic_writes"],upper=r.get("dual",{}).get("dual_upper"),lower=scan["native_fp32_primal_lower"],
                peak_active=max((d["active_constraints"] for d in r["rounds"]),default=0),total_constraints=r["total_constraints"],scan=scan,dual_bounds=bounds)

def audit(raw):
    results=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==24 and set(f["train_keys"]).isdisjoint(f["held_keys"])
        base=f["arms"]["dense"];sparse=f["arms"]["sparse"]
        assert base["fit"]==sparse["fit"] and base["selected"]==sparse["selected"] and base["protected"]==sparse["protected"]
        summaries={}
        for name,arm in f["arms"].items():
            one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored")}
            one.update(arm)
            kwargs={"certificate_auditor":audit_sparse_owner} if name=="sparse" else {}
            summaries[name]=audit_native({"fixtures":[one]},arm_names=ARMS,**kwargs)[0]
        for a,b in zip(base["rows"],sparse["rows"],strict=True):
            assert (a["key"],a["world"],a["expected"],a["target"])==(b["key"],b["world"],b["expected"],b["target"])
            x=a["arms"]["none_fixed"]["first"];y=b["arms"]["none_fixed"]["first"]
            assert x["warm"]==y["warm"] and x["cues"][0]==y["cues"][0] and x["decision"]==y["decision"]
        results.append(dict(seed=f["seed"],fit_rollouts=summaries["dense"]["fit_rollouts"],fit_ticks=summaries["dense"]["fit_ticks"],fit_frames=summaries["dense"]["fit_frames"],arms=summaries))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SPARSE_TERMINAL_TRANSFER_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],[(k,None if a["certificate"] is None else a["certificate"]["status"],[(m,s["known_supported_exact"],s["invalid_halt"],s["actual_retry"],s["missed_action"]) for m,s in a["arms"].items()]) for k,a in r["arms"].items()])
if __name__=="__main__":main()
