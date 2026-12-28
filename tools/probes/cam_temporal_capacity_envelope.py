"""Detached constraint-family/key envelope from actual expanded TRAIN rows.

Never constructs a native owner or installs weights. The subset is a
mathematical diagnostic, NOT an admissible replacement for the full bank.
All natural terminal guards stay present in every subset.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch

from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,solve_sparse_terminal_margin
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_sparse_terminal_margin_audit import _floors,_dual,_scan,_native,_check_selected_round

POLICY=SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048,polish_rounds=4,fit_cap=96,terminal_cap=24)

def bank(f):
    a=f["train_attempts"][-1]
    assert a["update"] is not None
    m={(r["key"],r["world"]):r for r in a["fit"]};v=a["fit"][0]["observed"][0]["vocab"]
    W=np.asarray(f["start_projector"],np.float32)
    X=np.asarray([m[j,w]["conditional"][p]["feature"] for j,w,p in a["selected"]],np.float32)
    Y=np.asarray([v.index(m[j,w]["target"] if p==0 else f["eos_id"]) for j,w,p in a["selected"]],np.int64)
    T=np.asarray([m[j,w]["conditional"][p]["feature"] for j,w,p in a["protected"]],np.float32)
    selectors={"content_only":[i for i,(j,w,p) in enumerate(a["selected"]) if w in ("A","B","C")],
               "action_only":[i for i,(j,w,p) in enumerate(a["selected"]) if w not in ("A","B","C")],
               "first_four_keys":[i for i,(j,w,p) in enumerate(a["selected"]) if j<4],
               "first_two_keys":[i for i,(j,w,p) in enumerate(a["selected"]) if j<2]}
    return W,X,Y,T,v.index(f["eos_id"]),selectors

def run(raw,raw_sha):
    out=[]
    for f in raw["fixtures"]:
        assert f["chosen_train_cap"] is None and f["train_attempts"][-1]["update"]["status"]=="certified_infeasible"
        W,X,Y,T,eos,selectors=bank(f);cases={}
        for name,ids in selectors.items():
            xx=X[ids];yy=Y[ids];C,r=solve_sparse_terminal_margin(torch.from_numpy(W),torch.from_numpy(xx),torch.from_numpy(yy),torch.from_numpy(T),eos,POLICY)
            cases[name]=dict(indices=ids,bank_sha256=data_sha256([torch.from_numpy(a) for a in (xx,yy,T)]),
                             candidate=None if C is None else C.tolist(),receipt=r)
            print(f["seed"],name,len(ids),len(T),r["status"],r.get("dual",{}).get("dual_upper"),flush=True)
        out.append(dict(seed=f["seed"],source_sha256=f["source_sha256"],W0_sha256=data_sha256(torch.from_numpy(W)),cases=cases))
    return dict(status="DETACHED_TEMPORAL_CAPACITY_ENVELOPE",raw_sha256=raw_sha,actual_native_owner_writes=0,actual_native_training_ticks=0,G3_tested=False,release_permitted=False,rows=out)

def audit(raw,report,raw_sha):
    assert report["status"]=="DETACHED_TEMPORAL_CAPACITY_ENVELOPE" and report["raw_sha256"]==raw_sha
    assert report["actual_native_owner_writes"]==report["actual_native_training_ticks"]==0 and not report["release_permitted"] and not report["G3_tested"]
    results=[]
    for f,row in zip(raw["fixtures"],report["rows"],strict=True):
        assert f["seed"]==row["seed"] and f["source_sha256"]==row["source_sha256"]
        W,X,Y,T,eos,selectors=bank(f);assert data_sha256(torch.from_numpy(W))==row["W0_sha256"]
        cases={}
        for name,ids in selectors.items():
            case=row["cases"][name];r=case["receipt"];assert case["indices"]==ids
            xx=X[ids];yy=Y[ids];assert data_sha256([torch.from_numpy(x) for x in (xx,yy,T)])==case["bank_sha256"]
            assert r["actual_projector_writes"]==r["physical_ticks"]==0 and not r["native_owner_installed"] and not r["release_permitted"]
            assert r["total_constraints"]==(len(xx)+len(T))*(W.shape[1]-1)+2*len(T)*W.shape[1] and r["radius"]==2
            floors,orig,native,nt0=_floors(W,T,eos,r["terminal_fraction"],r["margin"],7)
            expected=np.asarray(r["terminal_required_margins"],np.float64);assert np.max(np.abs(floors-expected))<2e-5
            bounds=[]
            for d in r["rounds"]:
                bound,_,_=_dual(W,xx,yy,T,eos,expected,r,d);bounds.append(bound)
            status=r["status"]
            if status=="certified_feasible":
                _check_selected_round(r);assert case["candidate"] is not None
                C=np.asarray(case["candidate"],np.float32)
            else:
                assert case["candidate"] is None
                C=W.copy()
                if status!="already_satisfied" and r["rounds"]:
                    _,cols,norm=_dual(W,xx,yy,T,eos,expected,r,r["rounds"][-1])
                    if norm>1e-14:
                        for j,g in cols.items():C[:,j]=(W[:,j].astype(np.float64)+g*r["radius"]*(1-1e-6)/norm).astype(np.float32)
            scan=_scan(W,C,xx,yy,T,eos,expected,nt0,r,block=7)
            for k in ("raw_lower","rounded_primal_lower","native_fp32_primal_lower","rounded_candidate_norm","protected_terminal_max_logit_drift","native_fp32_terminal_max_logit_drift"):
                assert abs(scan[k]-r["scan"][k])<2e-5*max(1.,abs(scan[k]))
            if status=="certified_feasible":assert min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])>=1e-6 and scan["rounded_candidate_norm"]<=2
            elif status=="certified_infeasible":assert min(bounds)<0 and r["dual"]["dual_upper"]<-1e-5
            elif status=="already_satisfied":assert min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])>=0
            else:assert status=="unresolved_no_candidate"
            cases[name]=dict(status=status,fit_rows=len(ids),protected_rows=len(T),upper=r.get("dual",{}).get("dual_upper"),lower=scan["native_fp32_primal_lower"],dual_bounds=bounds)
        results.append(dict(seed=f["seed"],cases=cases))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--audit",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    raw=json.loads(buf);sha=hashlib.sha256(buf).hexdigest();r=run(raw,sha)
    with a.out.open("x") as f:json.dump(r,f,separators=(",",":"),allow_nan=False)
    results=audit(raw,r,sha)
    with a.audit.open("x") as f:json.dump(dict(status="INDEPENDENT_DETACHED_TEMPORAL_CAPACITY_ENVELOPE_AUDIT",raw_sha256=sha,rows=results),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
