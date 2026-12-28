"""Detached actual-feature role/position factorization in orthonormal row spans.

No native owner, no decoder hook, no held query, no weight installation.
The same input row norm and joint Frobenius radius are maintained.
"""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
import torch

from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,solve_sparse_terminal_margin
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_sparse_terminal_margin_audit import _floors,_dual,_scan,_native,_check_selected_round
from tools.probes.cam_temporal_capacity_envelope import bank,POLICY

MODES=("shared","position","state_position","mixed_position","mixed_state_position")

def role(f,mode):
    mode=mode.removeprefix("mixed_")
    sel=f["train_attempts"][-1]
    m={(r["key"],r["world"]):r for r in sel["fit"]}
    def get(j,w,p):
        r=m[j,w];cue=r["cues"][len(r["observed"])+p];o=r["conditional"][p]
        assert cue["position"]==p and cue["source_ids"]==o["sources"]
        if mode=="shared":return "shared"
        if p>0:return "later"
        if mode=="position":return "first"
        if cue["supported"]:
            assert cue["state"]=="supported" and cue["scope_status"]=="known" and bool(cue["source_ids"])
            return "supported_first"
        if cue["scope_status"] in ("unknown","conflict"):
            assert cue["state"]==cue["scope_status"] and not cue["source_ids"]
            return "invalid_first"
        if cue["state"] in ("pending","searched_miss"):
            assert cue["scope_status"]=="known" and not cue["source_ids"]
            return "incomplete_first"
        raise ValueError("Unclassified actual first-position TRAIN receipt")
    return [get(*x) for x in sel["selected"]]+[get(*x) for x in sel["protected"]]

def digest(x):return data_sha256(torch.from_numpy(np.ascontiguousarray(x)))

def compress(W,X,T,groups,mode):
    allx=np.concatenate((X,T)).astype(np.float64);labels=sorted(set(groups))
    mixed=mode.startswith("mixed_")
    specs=[(g,[i for i,q in enumerate(groups) if q==g],.5 if mixed else 1.,0. if mixed else 1.) for g in labels]
    if mixed:
        alpha=math.sqrt(.75);specs.insert(0,("shared_residual",list(range(len(groups))),alpha,1/alpha))
    bases=[];offset=0
    for g,indices,coefficient,base_scale in specs:
        A=allx[indices];_,sig,vh=np.linalg.svd(A,full_matrices=False)
        rank=int(np.sum(sig>max(A.shape)*np.finfo(np.float64).eps*sig[0]));Q=vh[:rank].T.copy()
        assert rank>0 and np.max(np.abs(Q.T@Q-np.eye(rank)))<1e-10
        assert np.max(np.linalg.norm(A-A@Q@Q.T,axis=1))<1e-8*max(1.,float(np.max(np.linalg.norm(A,axis=1))))
        bases.append(dict(group=g,indices=indices,offset=offset,rank=rank,basis=Q.tolist(),singular_values=sig.tolist(),
                          coefficient=coefficient,baseline_scale=base_scale))
        offset+=rank
    Z=np.zeros((len(allx),offset),np.float32);V=np.zeros((offset,W.shape[1]),np.float32)
    for b in bases:
        Q=np.asarray(b["basis"],np.float64);i=b["indices"];sl=slice(b["offset"],b["offset"]+b["rank"])
        Z[i,sl]=(b["coefficient"]*(allx[i]@Q)).astype(np.float32)
        V[sl]=(b["baseline_scale"]*(Q.T@W.astype(np.float64))).astype(np.float32)
    return bases,V,Z[:len(X)].copy(),Z[len(X):].copy()

def lift_scan(W,X,Y,T,eos,groups,bases,V,C):
    Z=np.concatenate((X,T)).astype(np.float32);labels=np.concatenate((Y,np.full(len(T),eos)))
    native=np.empty((len(Z),W.shape[1]),np.float32);raw64=np.empty_like(native,dtype=np.float64)
    mixed=any(b["group"]=="shared_residual" for b in bases);norm2=0.;deltas={}
    for b in bases:
        Q=np.asarray(b["basis"],np.float64);sl=slice(b["offset"],b["offset"]+b["rank"])
        delta=Q@(C[sl].astype(np.float64)-V[sl].astype(np.float64))
        if mixed:
            delta=delta.astype(np.float32).astype(np.float64)
            norm2+=float(np.sum(delta*delta,dtype=np.float64))
        deltas[b["group"]]=b["coefficient"]*delta
    for g in sorted(set(groups)):
        i=[n for n,q in enumerate(groups) if q==g]
        delta=deltas[g]+deltas.get("shared_residual",0.)
        lifted=(W.astype(np.float64)+delta).astype(np.float32)
        if not mixed:
            effective=lifted.astype(np.float64)-W.astype(np.float64)
            norm2+=float(np.sum(effective*effective,dtype=np.float64))
        native[i]=_native(Z[i],lifted)
        raw64[i]=Z[i].astype(np.float64)@lifted.astype(np.float64)
    orig=_native(T,W);floors,_,_,_=_floors(W,T,eos,.5,.15,7)
    def margin(z):
        target=z[np.arange(len(z)),labels];r=z.copy();r[np.arange(len(r)),labels]=-np.inf
        return target-r.max(axis=1)
    n=len(X);m32=margin(native);m64=margin(raw64);drift32=float(np.max(np.abs(native[n:]-orig)));drift64=float(np.max(np.abs(raw64[n:]-T.astype(np.float64)@W.astype(np.float64))))
    lower32=min(float(m32[:n].min())-.15,float((m32[n:]-floors).min()),1.5-drift32)
    lower64=min(float(m64[:n].min())-.15,float((m64[n:]-floors).min()),1.5-drift64)
    norm=math.sqrt(norm2)
    return dict(native_fp32_lower=lower32,native_fp64_lower=lower64,terminal_drift_fp32=drift32,terminal_drift_fp64=drift64,
                joint_lifted_radius=norm,full_original_witness=bool(min(lower32,lower64)>=1e-6 and norm<=2.))


def run(raw,raw_sha):
    rows=[]
    for f in raw["fixtures"]:
        assert f["chosen_train_cap"] is None
        W,X,Y,T,eos,_=bank(f);cases={}
        for mode in MODES:
            groups=role(f,mode);bases,V,xx,tt=compress(W,X,T,groups,mode)
            assert np.max(np.abs(_native(xx,V)-_native(X,W)))<2e-5 and np.max(np.abs(_native(tt,V)-_native(T,W)))<2e-5
            C,r=solve_sparse_terminal_margin(torch.from_numpy(V),torch.from_numpy(xx),torch.from_numpy(Y),torch.from_numpy(tt),eos,POLICY)
            # Even a rounded compressed witness is not admitted on original
            # features unless the actual lifted full-rival scan passes.
            lifted=lift_scan(W,X,Y,T,eos,groups,bases,V,C.numpy()) if C is not None else None
            cases[mode]=dict(groups=groups,bases=bases,compressed_projector=V.tolist(),compressed_X=xx.tolist(),compressed_T=tt.tolist(),
                            bank_sha256=data_sha256([torch.from_numpy(a) for a in (xx,Y,tt)]),w0_sha256=digest(V),candidate=None if C is None else C.tolist(),
                            receipt=r,lifted=lifted)
            print(f["seed"],mode,[b["rank"] for b in bases],r["status"],r.get("dual",{}).get("dual_upper"),lifted,flush=True)
        rows.append(dict(seed=f["seed"],source_sha256=f["source_sha256"],W0_sha256=digest(W),cases=cases))
    return dict(status="DETACHED_ACTUAL_TEMPORAL_FACTORIZATION",raw_sha256=raw_sha,actual_native_owner_writes=0,actual_native_training_ticks=0,G3_tested=False,release_permitted=False,rows=rows)

def audit(raw,report,raw_sha):
    assert report["status"]=="DETACHED_ACTUAL_TEMPORAL_FACTORIZATION" and report["raw_sha256"]==raw_sha
    assert report["actual_native_owner_writes"]==report["actual_native_training_ticks"]==0 and not report["release_permitted"] and not report["G3_tested"]
    results=[]
    for f,row in zip(raw["fixtures"],report["rows"],strict=True):
        assert f["seed"]==row["seed"] and f["source_sha256"]==row["source_sha256"]
        W,X,Y,T,eos,_=bank(f);assert digest(W)==row["W0_sha256"]
        original=np.concatenate((X,T));cases={}
        for mode in MODES:
            case=row["cases"][mode];groups=role(f,mode);assert groups==case["groups"]
            V=np.asarray(case["compressed_projector"],np.float32);xx=np.asarray(case["compressed_X"],np.float32);tt=np.asarray(case["compressed_T"],np.float32)
            A=np.concatenate((xx,tt));assert digest(V)==case["w0_sha256"] and data_sha256([torch.from_numpy(a) for a in (xx,Y,tt)])==case["bank_sha256"]
            offset=0;max_projection=0.;reconstructed=np.zeros_like(A);mixed=mode.startswith("mixed_")
            expected_groups=(["shared_residual"] if mixed else [])+sorted(set(groups))
            assert [b["group"] for b in case["bases"]]==expected_groups
            for b in case["bases"]:
                Q=np.asarray(b["basis"],np.float64);i=b["indices"];rank=b["rank"];sl=slice(offset,offset+rank)
                common=b["group"]=="shared_residual"
                expected_i=list(range(len(groups))) if common else [j for j,g in enumerate(groups) if g==b["group"]]
                coefficient=math.sqrt(.75) if common else .5 if mixed else 1.
                scale=1/coefficient if common else 0. if mixed else 1.
                assert b["offset"]==offset and i==expected_i and b["coefficient"]==coefficient and b["baseline_scale"]==scale
                assert Q.shape==(W.shape[0],rank) and np.max(np.abs(Q.T@Q-np.eye(rank)))<1e-10
                rows=original[i].astype(np.float64);max_projection=max(max_projection,float(np.max(np.linalg.norm(rows-(rows@Q)@Q.T,axis=1))))
                reconstructed[i,sl]=(coefficient*(rows@Q)).astype(np.float32)
                assert np.max(np.abs(V[sl]-(scale*(Q.T@W.astype(np.float64))).astype(np.float32)))<1e-6
                offset+=rank
            assert np.max(np.abs(A-reconstructed))<1e-6 and offset==V.shape[0] and max_projection<1e-6
            assert np.max(np.abs(np.linalg.norm(A.astype(np.float64),axis=1)-np.linalg.norm(original.astype(np.float64),axis=1)))<1e-5
            assert np.max(np.abs(_native(A,V)-_native(original,W)))<2e-5
            r=case["receipt"];assert r["actual_projector_writes"]==r["physical_ticks"]==0 and not r["native_owner_installed"] and not r["release_permitted"]
            assert r["total_constraints"]==(len(X)+len(T))*(W.shape[1]-1)+2*len(T)*W.shape[1] and r["radius"]==2
            floors,orig,native,nt0=_floors(V,tt,eos,.5,.15,7);expected=np.asarray(r["terminal_required_margins"],np.float64);assert np.max(np.abs(floors-expected))<2e-5
            bounds=[]
            for d in r["rounds"]:
                ub,_,_=_dual(V,xx,Y,tt,eos,expected,r,d);bounds.append(ub)
            status=r["status"]
            if status=="certified_feasible":
                _check_selected_round(r);assert case["candidate"] is not None;C=np.asarray(case["candidate"],np.float32)
            else:
                assert case["candidate"] is case["lifted"] is None;C=V.copy()
                if status!="already_satisfied" and r["rounds"]:
                    _,cols,norm=_dual(V,xx,Y,tt,eos,expected,r,r["rounds"][-1])
                    if norm>1e-14:
                        for j,g in cols.items():C[:,j]=(V[:,j].astype(np.float64)+g*2*(1-1e-6)/norm).astype(np.float32)
            scan=_scan(V,C,xx,Y,tt,eos,expected,nt0,r,block=7)
            for k in ("raw_lower","rounded_primal_lower","native_fp32_primal_lower","rounded_candidate_norm","protected_terminal_max_logit_drift","native_fp32_terminal_max_logit_drift"):
                assert abs(scan[k]-r["scan"][k])<2e-5*max(1.,abs(scan[k]))
            if status=="certified_feasible":
                assert min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])>=1e-6 and scan["rounded_candidate_norm"]<=2
                lifted=lift_scan(W,X,Y,T,eos,groups,case["bases"],V,C)
                for k,v in lifted.items():
                    if isinstance(v,bool):assert case["lifted"][k] is v
                    else:assert abs(case["lifted"][k]-v)<2e-5
            elif status=="certified_infeasible":assert min(bounds)<0 and r["dual"]["dual_upper"]<-1e-5;lifted=None
            elif status=="already_satisfied":assert min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])>=0;lifted=None
            else:assert status=="unresolved_no_candidate";lifted=None
            cases[mode]=dict(status=status,compressed_dimension=V.shape[0],groups={b["group"]:dict(rank=b["rank"],rows=len(b["indices"])) for b in case["bases"]},
                             upper=r.get("dual",{}).get("dual_upper"),lower=scan["native_fp32_primal_lower"],lifted=lifted,max_projection_error=max_projection)
        results.append(dict(seed=f["seed"],cases=cases))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--audit",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    raw=json.loads(buf);sha=hashlib.sha256(buf).hexdigest();r=run(raw,sha)
    data=json.dumps(r,separators=(",",":"),allow_nan=False).encode()
    if a.out.suffix==".gz":
        with a.out.open("xb") as f:f.write(gzip.compress(data,mtime=0))
    else:
        with a.out.open("xb") as f:f.write(data)
    results=audit(raw,r,sha)
    with a.audit.open("x") as f:json.dump(dict(status="INDEPENDENT_DETACHED_ACTUAL_TEMPORAL_FACTORIZATION_AUDIT",raw_sha256=sha,rows=results),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
