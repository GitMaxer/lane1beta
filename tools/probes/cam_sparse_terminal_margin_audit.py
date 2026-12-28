"""Independent NumPy full-rival scan and sparse dual replay, no solver imports.

Reconstruct the archived TRAIN bank and deterministic artificial rival lift.
Verify actual rounded candidate patch, all rivals and signed drift, full
native-style FP32 row products, and sparse feasible simplex dual independently.
"""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256

def _bank(row):
    fit={(r["key"],r["world"]):r for r in row["fit"]};v=row["fit"][0]["observed"][0]["vocab"]
    assert all(j in row["train_keys"] and j not in row["held_keys"] for j,w,p in row["selected"]+row["protected"])
    X=np.asarray([fit[j,w]["conditional"][p]["feature"] for j,w,p in row["selected"]],np.float32)
    Y=np.asarray([v.index(fit[j,w]["target"] if p==0 else row["eos_id"]) for j,w,p in row["selected"]],np.int64)
    T=np.asarray([fit[j,w]["conditional"][p]["feature"] for j,w,p in row["protected"]],np.float32)
    W=np.asarray(row["start_projector"],np.float32);eos=v.index(row["eos_id"])
    return W,X,Y,T,eos

def _native(A,W):
    t=torch.from_numpy(A);w=torch.from_numpy(W)
    return torch.stack([x@w for x in t]).numpy()

def _margin(z,y):
    mask=np.array(z,copy=True);mask[np.arange(len(y)),y]=-np.inf
    return z[np.arange(len(y)),y]-mask.max(1)

def _lift(W,Y,eos,n,declared,kind):
    d,b=W.shape;expected=[j for j in range(b) if j!=eos and j not in set(Y.tolist())]
    assert declared==expected and n>=b
    out=np.empty((d,n),dtype=np.float32);out[:,:b]=W
    for lo in range(b,n,127):
        hi=min(n,lo+127)
        ids=list(range(lo-b,hi-b));left=[expected[i%len(expected)] for i in ids]
        if kind=="detached_synthetic_convex_rivals":
            right=[expected[(i//len(expected)+i+1)%len(expected)] for i in ids]
            alpha=np.asarray([((i*2654435761)%1023+1)/1024 for i in ids],np.float32)
            out[:,lo:hi]=W[:,left]*alpha[None,:]+W[:,right]*(np.float32(1.)-alpha[None,:])
        else:
            assert kind=="detached_synthetic_duplicate_rivals"
            out[:,lo:hi]=W[:,left]
    return out

def _floors(W,T,eos,alpha,m,block):
    t=T.astype(np.float64);target=t@W[:,eos].astype(np.float64);rival=np.full(len(T),-np.inf)
    for lo in range(0,W.shape[1],block):
        hi=min(W.shape[1],lo+block);z=t@W[:,lo:hi].astype(np.float64)
        if lo<=eos<hi:z[:,eos-lo]=-np.inf
        rival=np.maximum(rival,z.max(1))
    original=target-rival
    nt=_native(T,W);native=_margin(nt,np.full(len(T),eos)).astype(np.float64)
    assert min(original.min(),native.min())>1e-6
    return np.maximum(m,alpha*np.maximum(original,native)),original,native,nt

def _dual(W,X,Y,T,eos,floors,r,d):
    allx=np.concatenate((X,T)).astype(np.float64);n=len(X);k=len(T);v=W.shape[1]
    cols={};mass=[];linear=[];seen=set()
    for w in d["simplex_weights"]:
        kind,row,j,sign,weight=(w[z] for z in ("kind","row","column","sign","weight"))
        assert all(type(a) is int for a in (kind,row,j,sign)) and 0<=j<v and type(weight) in (float,int) and math.isfinite(weight) and 0<weight<=1
        assert (kind,row,j,sign) not in seen;seen.add((kind,row,j,sign));mass.append(weight)
        if kind==0:
            assert 0<=row<n and j!=Y[row] and sign==0
            target=int(Y[row]);lits=[(target,1),(j,-1)]
            g=float(allx[row]@(W[:,target].astype(np.float64)-W[:,j].astype(np.float64)))-r["margin"]
        elif kind==1:
            assert n<=row<n+k and j!=eos and sign==0
            lits=[(eos,1),(j,-1)]
            g=float(allx[row]@(W[:,eos].astype(np.float64)-W[:,j].astype(np.float64)))-floors[row-n]
        else:
            assert kind==2 and n<=row<n+k and sign in (-1,1)
            lits=[(j,sign)];g=r["terminal_drift_cap"]
        linear.append(float(weight*g))
        for col,s in lits:
            if col not in cols:cols[col]=np.zeros(W.shape[0],np.float64)
            cols[col]+=weight*s*allx[row]
    assert 1<=len(mass)<=d["active_constraints"]<=r["configured_active_cap"]
    assert abs(math.fsum(mass)-1.)<1e-10
    assert d["active_gram_entries"]==d["active_constraints"]**2 and len(cols)<=d["dual_columns"]
    a=math.fsum(linear);norm=math.sqrt(math.fsum(float(g@g) for g in cols.values()))
    exact=a+r["radius"]*norm;reported=d["dual_upper"]
    assert abs(d["dual_a"]-a)<1e-7*max(1.,abs(a)) and abs(d["dual_b"]-norm)<1e-7*max(1.,norm)
    assert reported+1e-7>=exact and abs(reported-exact-d["dual_numeric_pad"])<1e-7*max(1.,abs(exact))
    return exact,cols,norm

def _scan(W,C,X,Y,T,eos,floors,nt0,r,block=127):
    x=X.astype(np.float64);t=T.astype(np.float64);a=np.concatenate((x,t));target=np.concatenate((Y,np.full(len(T),eos)))
    th=np.concatenate((np.full(len(X),r["margin"]),floors));d=r["terminal_drift_cap"]
    target_w=C[:,target].T.astype(np.float64);target_z=(a*target_w).sum(1)
    target_scale=(np.abs(a)*np.abs(target_w)).sum(1)
    lowest=np.inf;padded=np.inf;drift=0.;norm_parts=[]
    for lo in range(0,W.shape[1],block):
        hi=min(W.shape[1],lo+block);c=C[:,lo:hi].astype(np.float64);delta=c-W[:,lo:hi].astype(np.float64)
        assert np.isfinite(c).all() and np.isfinite(delta).all()
        scores=a@c;slack=target_z[:,None]-scores-th[:,None]
        mask=np.flatnonzero((target>=lo)&(target<hi));slack[mask,target[mask]-lo]=np.inf
        scale=target_scale[:,None]+np.abs(a)@np.abs(c)+np.abs(th[:,None])
        td=t@delta;drift=max(drift,float(np.abs(td).max()))
        drift_slack=d-np.abs(td)
        lowest=min(lowest,float(slack.min()),float(drift_slack.min()))
        padded=min(padded,float((slack-1e-8*np.maximum(1.,scale)).min()),float((drift_slack-1e-8*np.maximum(1.,np.abs(t)@np.abs(delta)+d)).min()))
        norm_parts.append(float(np.sum(delta*delta,dtype=np.float64)))
    norm=math.sqrt(math.fsum(norm_parts))
    fit_m=_margin(_native(X,C),Y);nt=_native(T,C);tm=_margin(nt,np.full(len(T),eos))
    nd=float(np.abs(nt-nt0).max())
    native=min(float(fit_m.min())-r["margin"],float((tm.astype(np.float64)-floors).min()),d-nd)
    return dict(raw_lower=float(lowest),rounded_primal_lower=float(padded),native_fp32_primal_lower=native,
                rounded_candidate_norm=norm,protected_terminal_max_logit_drift=drift,native_fp32_terminal_max_logit_drift=nd,
                fit_rivals=len(X)*(W.shape[1]-1),terminal_rivals=len(T)*(W.shape[1]-1),signed_drift=2*len(T)*W.shape[1])

def _check_selected_round(r):
    i=r.get("selected_round",len(r["rounds"])-1)
    assert type(i) is int and 0<=i<len(r["rounds"])
    assert r["rounds"][i]["admitted"] and r["rounds"][i]["scan"]==r["scan"]
    if "selected_round" in r:
        admitted=[k for k,q in enumerate(r["rounds"]) if q["admitted"]]
        score=lambda q:min(q["scan"]["rounded_primal_lower"],q["scan"]["native_fp32_primal_lower"])
        assert r["first_admitted_round"]==admitted[0] and i==max(admitted,key=lambda k:score(r["rounds"][k]))
        assert i<=r["first_admitted_round"]+r["polish_rounds"]
        upper=min(q["dual_upper"] for q in r["rounds"])
        assert r["best_dual_upper"]==upper
        assert abs(r["certified_gap_upper"]-max(0.,upper-score(r["rounds"][i])))<1e-10
        assert r["dual"]["simplex_weights"]==r["rounds"][i]["simplex_weights"]
    return i

def audit(raw,archive_dir):
    assert not raw["G3_tested"] and not raw["release_permitted"]
    assert raw["actual_native_owner_writes"]==raw["actual_native_training_ticks"]==0
    archives={};result=[]
    for row in raw["fixtures"]:
        name=row["capture_archive"];assert Path(name).name==name
        if name not in archives:
            buf=gzip.decompress((archive_dir/name).read_bytes());archives[name]=(hashlib.sha256(buf).hexdigest(),json.loads(buf))
        digest,source=archives[name];assert digest==row["capture_archive_sha256"]
        f=next(q for q in source["fixtures"] if q["seed"]==row["seed"])
        assert f["source_sha256"]==row["capture_source_sha256"]
        W0,X,Y,T,eos=_bank(f)
        assert data_sha256(torch.from_numpy(W0))==row["input_projector_sha256"]
        assert data_sha256([torch.from_numpy(a) for a in (X,Y,T)])==row["bank_sha256"]
        assert row["dense_reference"]["status"]==f["update"]["status"]
        cases=[]
        for case in row["cases"]:
            r=case["receipt"];v=case["vocab"];W=_lift(W0,Y,eos,v,case["lift_rivals"],case["kind"])
            assert (case["kind"]=="actual_frozen_native_columns")== (v==W0.shape[1])
            assert data_sha256(torch.from_numpy(W))==case["input_sha256"]
            assert r["actual_projector_writes"]==r["physical_ticks"]==0 and not r["native_owner_installed"] and not r["release_permitted"]
            assert r["total_constraints"]==(len(X)+len(T))*(v-1)+2*len(T)*v
            current_floors,orig,native,nt0=_floors(W,T,eos,r["terminal_fraction"],r["margin"],127)
            floors=np.asarray(r["terminal_required_margins"],np.float64)
            # Archive FP32 matvec uses its original CPU kernel. A replay may
            # differ by a few ULPs; keep its actual archived dual floors and
            # independently enforce the stricter current floors below.
            assert np.max(np.abs(current_floors-floors))<2e-5
            assert np.max(np.abs(orig-r["terminal_original_margins"]))<1e-7
            assert np.max(np.abs(native-r["native_original_terminal_margins"]))<2e-5
            assert len(r["rounds"])<=r["outer_budget"]
            previous=0
            bounds=[]
            for ri,d in enumerate(r["rounds"]):
                if d.get("warm_started"):
                    assert ri>0 and d["initial_simplex_weights"]==r["rounds"][ri-1]["simplex_weights"]
                    assert any(q["admitted"] for q in r["rounds"][:ri])
                elif "initial_simplex_weights" in d:assert d["initial_simplex_weights"]==[]
                assert previous<=d["active_constraints"]<=r["configured_active_cap"]
                previous=d["active_constraints"];assert 0<=d["iterations"]<=r["inner_budget"]
                bound,_,_=_dual(W,X,Y,T,eos,floors,r,d);bounds.append(bound)
                assert d["scan"]["checked_fit_rivals"]==len(X)*(v-1)
                assert d["scan"]["checked_terminal_rivals"]==len(T)*(v-1)
                assert d["scan"]["checked_signed_terminal_drift"]==2*len(T)*v
            status=r["status"];C=W.copy()
            if status=="certified_feasible":
                cols=case["changed_columns"];patch=np.asarray(case["candidate_patch"],np.float32)
                assert len(cols)==len(set(cols)) and cols==sorted(cols) and all(0<=j<v for j in cols)
                assert patch.shape==(len(W),len(cols)) and len(cols)>0
                C[:,cols]=patch
                assert data_sha256(torch.from_numpy(C))==case["candidate_sha256"]
                assert all(np.any(C[:,j]!=W[:,j]) for j in cols)
                _check_selected_round(r)
            elif status=="already_satisfied":
                assert not r["rounds"] and case["candidate_sha256"] is None and not case["changed_columns"] and not case["candidate_patch"]
            else:
                assert status in ("certified_infeasible","unresolved_no_candidate")
                assert case["candidate_sha256"] is None and not case["changed_columns"] and not case["candidate_patch"] and not any(d["admitted"] for d in r["rounds"])
                # Reconstruct the actual detached last round's numerical
                # candidate from its feasible sparse dual (never install it).
                _,cols,norm=_dual(W,X,Y,T,eos,floors,r,r["rounds"][-1])
                if norm>1e-14:
                    for j,g in cols.items():C[:,j]=(W[:,j].astype(np.float64)+g*r["radius"]*(1-1e-6)/norm).astype(np.float32)
            scan=_scan(W,C,X,Y,T,eos,floors,nt0,r)
            for name in ("raw_lower","rounded_primal_lower","native_fp32_primal_lower","rounded_candidate_norm","protected_terminal_max_logit_drift","native_fp32_terminal_max_logit_drift"):
                assert abs(scan[name]-r["scan"][name])<2e-5*max(1.,abs(scan[name])),(v,name,scan[name],r["scan"][name])
            if status=="certified_feasible":
                assert min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])>=1e-6
                if np.any(current_floors>floors):
                    current=_scan(W,C,X,Y,T,eos,np.maximum(floors,current_floors),nt0,r)
                    assert min(current["rounded_primal_lower"],current["native_fp32_primal_lower"])>=1e-6
                assert scan["rounded_candidate_norm"]<=r["radius"]
                assert max(scan["protected_terminal_max_logit_drift"],scan["native_fp32_terminal_max_logit_drift"])<=r["terminal_drift_cap"]
                assert scan["rounded_primal_lower"]<=r["dual"]["dual_upper"]+1e-5
            elif status=="certified_infeasible":
                assert r["dual"]["dual_upper"]<-1e-5 and min(bounds)<0
            elif status=="already_satisfied":
                assert min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])>=0
            cases.append(dict(vocab=v,status=status,checked_constraints=r["total_constraints"],peak_active=max((x["active_constraints"] for x in r["rounds"]),default=0),
                              rounds=len(r["rounds"]),dual_bounds=bounds,scan=scan,changed_columns=len(case["changed_columns"])))
            del W,C
        result.append(dict(seed=row["seed"],cases=cases))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--archive-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    results=audit(json.loads(buf),a.archive_dir)
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_FULL_RIVAL_SPARSE_TERMINAL_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),fixtures=results),f,indent=2,allow_nan=False)
    for row in results:print(row["seed"],[(c["vocab"],c["status"],c["peak_active"],c["scan"]["native_fp32_primal_lower"]) for c in row["cases"]])
if __name__=="__main__":main()
