"""Real WISDM two-hop partial transport complement audit.

Benchmark-only rowspace algebra, not a production GOA operator.
Independent FIT/CAL actor sets per hop, separate chain CAL, held source
predictions committed before opening physically separate intermediate/
target audit shard. Exact machine-null linear combinations only; no
approximate direction, unknown intermediate/target fill never authority.
"""
from __future__ import annotations

import argparse,json
from dataclasses import dataclass,field
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA
from .chart_influence import fit_influence
from .benchmark_stable_subspace import fold_bases
from .stable_subspace import select_stable_subspace,canonical_rows
from .benchmark_wisdm_interspace import weights,moments,grouped_select
from .rank_selection_fast import select_rank_family_fast
from .reduced_rank_interspace import RankMap

@dataclass(frozen=True)
class Hop:
    model:RankMap
    xm:np.ndarray
    xs:np.ndarray
    ym:np.ndarray
    ys:np.ndarray
    fit_groups:tuple
    stable_coeff:np.ndarray
    stable_support:float
    fit_ms:float
    execution_permitted:bool=field(default=False,init=False)

    @property
    def map_bytes(self):
        return self.model.map_bytes+sum(a.nbytes for a in (self.xm,self.xs,self.ym,self.ys))

def fit_hop(x,y,g,rank):
    t0=perf_counter();f=fit_influence(x,y,g,task="wisdm",kind="rank",rank=rank)
    m=f.base
    sub=select_stable_subspace(m.model.Q,fold_bases(f),threshold=.80)
    return Hop(m.model,m.xm,m.xs,m.ym,m.ys,tuple(sorted(set(map(int,g)))),
               sub.coefficients,sub.worst_principal_support,1000*(perf_counter()-t0))

@dataclass(frozen=True)
class ChainGeometry:
    R1:np.ndarray
    R2:np.ndarray
    V1:np.ndarray
    V2:np.ndarray
    leakage:np.ndarray
    singular_values:tuple[float,...]
    null_coeff:np.ndarray
    target_basis:np.ndarray
    null_tolerance:float
    null_residual:float
    stable_restricted:bool
    execution_permitted:bool=field(default=False,init=False)

    @property
    def exact_rank(self):return self.null_coeff.shape[1]

def chain_geometry(h1,h2,*,stable=False):
    if set(h1.fit_groups)&set(h2.fit_groups):raise ValueError("dependent hop FIT groups")
    if len(h1.ym)!=len(h2.xm)or np.any(h1.ys<=0)or np.any(h2.xs<=0):
        raise ValueError("same explicit intermediate coordinate width")
    V1=h1.stable_coeff if stable else np.eye(h1.model.effective_rank)
    V2=h2.stable_coeff if stable else np.eye(h2.model.effective_rank)
    R1=V1.T@h1.model.Q;R2=V2.T@h2.model.Q
    # y1 normalized -> raw intermediate -> x2 normalized: diagonal D.
    # Unknown residual delta has delta R1.T=0, so downstream output
    # combination c is determined iff (I-R1.T R1) D P2 V2 c=0.
    W=(h1.ys/h2.xs)[:,None]*(h2.model.P@V2)
    L=(np.eye(len(h1.ys))-R1.T@R1)@W
    shape=L.shape;k=shape[1]
    tol=128*np.finfo(float).eps*max(shape)*max(1.,float(np.linalg.norm(W,ord=2))if k else 0.)
    if not len(R1)or not len(R2):
        return ChainGeometry(R1,R2,V1,V2,L,(),np.zeros((k,0)),np.zeros((0,R2.shape[1])),
                             float(tol),0.,stable)
    _,s,Vt=np.linalg.svd(L,full_matrices=True)
    # Strict machine-null only. Values in the ambiguity band are treated
    # as nonzero, not licensed by a statistical noise/radius assumption.
    ids=[i for i in range(k)if i>=len(s)or s[i]<=tol/16]
    N=Vt[ids].T if ids else np.zeros((k,0))
    if len(ids):
        projector=(R2.T@N)@(R2.T@N).T
        basis=canonical_rows(projector,len(ids));N=R2@basis.T
        residual=float(np.linalg.norm(L@N,ord=2))
        if residual>tol:
            N=np.zeros((k,0));basis=np.zeros((0,R2.shape[1]));residual=0.
    else:basis=np.zeros((0,R2.shape[1]));residual=0.
    return ChainGeometry(R1,R2,V1,V2,L,tuple(map(float,s)),N,basis,float(tol),residual,stable)

def predict_chain(h1,h2,geom,source):
    """Source-only predictions: diagnostic filling explicitly labelled."""
    x=(np.asarray(source)-h1.xm)/h1.xs
    u=(x@h1.model.P)@geom.V1
    mid_normal=u@geom.R1+h1.model.origin
    mid_raw=mid_normal*h1.ys+h1.ym
    z=((mid_raw-h2.xm)/h2.xs)@h2.model.P@geom.V2
    filled=(z@geom.R2+h2.model.origin)*h2.ys+h2.ym
    exact=z@geom.null_coeff
    return dict(known_intermediate=u,downstream_overlap_diagnostic=z,naive_fill_diagnostic=filled,
                exact_overlap=exact)

def audit_leakage(h1,h2,geom,source,actual_mid,committed):
    """After source-only prediction commitment, measure unknown contribution."""
    y=(np.asarray(actual_mid)-h1.ym)/h1.ys
    r=y-h1.model.origin;true_u=r@geom.R1.T
    unknown=r-true_u@geom.R1
    W=(h1.ys/h2.xs)[:,None]*(h2.model.P@geom.V2)
    known_effect=((true_u-committed["known_intermediate"])@geom.R1)@W
    unknown_effect=unknown@W
    oracle=((actual_mid-h2.xm)/h2.xs)@h2.model.P@geom.V2
    difference=oracle-committed["downstream_overlap_diagnostic"]
    residual=float(np.max(abs(difference-known_effect-unknown_effect)))if difference.size else 0.
    # Exact retained combination cannot see unknown intermediate signal.
    null_resid=float(np.max(abs(unknown_effect@geom.null_coeff)))if geom.exact_rank else 0.
    if residual>1e-10*max(1.,float(np.max(abs(difference)))if difference.size else 0.):
        raise AssertionError("unknown+known transport decomposition")
    return dict(unknown_effect=unknown_effect,known_effect=known_effect,oracle=oracle,
                difference=difference,decomposition_error=residual,null_effect_residual=null_resid)

def _groups(data,name):return set(map(int,data[name+"_g"]))

def _rms(x):
    a=np.asarray(x)
    return np.sqrt(np.mean(a*a,axis=-1)) if a.shape[-1]else np.full(len(a),np.nan)

def _hop_cal(h,geom_basis,V,x,y):
    yn=(y-h.ym)/h.ys
    pred=((x-h.xm)/h.xs)@h.model.P@V
    true=(yn-h.model.origin)@geom_basis.T
    return _rms(pred-true)

def _qualified(errors,groups,min_groups):
    return len(set(groups))>=min_groups and len(errors)>0 and np.isfinite(errors).all() and float(np.max(errors))<=1.5

def direct_models(public,budget):
    X,Y,g=(public["fit_direct_"+p]for p in ("x","y","g"))
    t0=perf_counter();w=weights(g);xm,xs=moments(X,w);ym,ys=moments(Y,w);x,y=(X-xm)/xs,(Y-ym)/ys
    setup_ms=1000*(perf_counter()-t0)
    z=np.r_[xm,xs,ym,ys];scale_bytes=z.nbytes;d=X.shape[1];q=Y.shape[1]
    t0=perf_counter();M,t,f=grouped_select(x,y,g);full_ms=1000*(perf_counter()-t0)
    max_rank=min(d,q,(budget-scale_bytes-8*q)//(8*(d+q)))
    ranks=tuple(k for k in (1,2,3,4,6,8,10,12)if k<=max_rank)
    if max_rank not in ranks:ranks=tuple(sorted((*ranks,max_rank)))
    t0=perf_counter();low=select_rank_family_fast(x,y,g,ranks=ranks).selection.best_rank;rank_ms=1000*(perf_counter()-t0)
    t0=perf_counter();mu=w@y;mean_ms=1000*(perf_counter()-t0)
    return dict(xm=xm,xs=xs,ym=ym,ys=ys,scale_bytes=scale_bytes,low_rank=low.effective_rank,
       setup_ms=setup_ms,fit_ms={"direct_full":full_ms,"direct_rank":rank_ms,"direct_mean":mean_ms},
       maps={"direct_full":(M.nbytes+t.nbytes+scale_bytes,lambda a:(((a-xm)/xs)@M+t)*ys+ym,None),
             "direct_rank":(low.map_bytes+scale_bytes,lambda a:low.predict((a-xm)/xs)*ys+ym,low),
             "direct_mean":(mu.nbytes+scale_bytes,lambda a:np.broadcast_to(mu*ys+ym,(len(a),len(mu))),None)})

def geometry_dict(g):
    return dict(stable_restricted=g.stable_restricted,hop1_known_rank=len(g.R1),hop2_known_rank=len(g.R2),
                exact_retained_rank=g.exact_rank,unknown_target_rank=g.R2.shape[1]-g.exact_rank,
                leakage_singular_values=g.singular_values,null_tolerance=g.null_tolerance,
                null_residual=g.null_residual)

def prepare_predictions(public,meta):
    """No audit arrays accepted. Return source predictions and commitment."""
    if "held_mid"in public or "held_y"in public:raise ValueError("held audit data not allowed")
    groups=tuple(set(meta[k])for k in ("fit1","fit2","cal1","cal2","cal_chain","held"))
    if any(groups[i]&groups[j]for i in range(len(groups))for j in range(i)):raise ValueError("dependent support groups")
    for k,g in zip(("fit1","fit2","cal1","cal2","cal_chain","held"),groups):
        if _groups(public,k)!=g:raise ValueError("wrong explicit actor groups")
    if _groups(public,"fit_direct")!=groups[0]|groups[1]or _groups(public,"cal_direct")!=groups[2]|groups[3]|groups[4]:
        raise ValueError("pooled same-budget groups")
    arms=[];heldx=public["held_x"];digest=sha256(json.dumps(tuple(public["held_id"]),separators=(",",":")).encode())
    for rank in (2,4):
        h1=fit_hop(*(public["fit1_"+p]for p in ("x","y","g")),rank)
        h2=fit_hop(*(public["fit2_"+p]for p in ("x","y","g")),rank)
        budget=h1.map_bytes+h2.map_bytes
        geoms={};preds={};geo_ms={};pred_ms={}
        for k in ("base","stable"):
            t0=perf_counter();geoms[k]=chain_geometry(h1,h2,stable=(k=="stable"));geo_ms[k]=1000*(perf_counter()-t0)
            t0=perf_counter();preds[k]=predict_chain(h1,h2,geoms[k],heldx);pred_ms[k]=1000*(perf_counter()-t0)
        direct=direct_models(public,budget)
        direct_pred={};direct_pred_ms={}
        for k,(_,fn,_)in direct["maps"].items():
            t0=perf_counter();direct_pred[k]=fn(heldx);direct_pred_ms[k]=1000*(perf_counter()-t0)
        # Every candidate prediction committed before opening audit, both
        # rank configs. Naive full fill explicitly diagnostic, exact
        # overlap empty when structural null does not exist.
        digest.update(str(rank).encode());digest.update(h1.model.digest.encode());digest.update(h2.model.digest.encode())
        for k,p in sorted(preds.items()):
            digest.update(k.encode())
            for key,v in sorted(p.items()):digest.update(key.encode());digest.update(str(v.shape).encode());digest.update(np.asarray(v,dtype="<f8").tobytes())
        for k,p in sorted(direct_pred.items()):digest.update(k.encode());digest.update(str(p.shape).encode());digest.update(np.asarray(p,dtype="<f8").tobytes())
        arms.append((rank,h1,h2,budget,geoms,preds,direct,direct_pred,geo_ms,pred_ms,direct_pred_ms))
    return arms,digest.hexdigest()

def evaluate(public,audit,meta,arms,commitment):
    # First use of held intermediate/target values, after source
    # predictions frozen and committed. Ensure exact source identity join.
    for p in ("id","g","act"):
        if not np.array_equal(public["held_"+p],audit["held_"+p]):raise ValueError("held audit identity mismatch")
    rows=[];geometry=[]
    hx,hy,mid=public["held_x"],audit["held_y"],audit["held_mid"]
    for rank,h1,h2,budget,geoms,preds,direct,direct_pred,geo_ms,pred_ms,direct_pred_ms in arms:
        audits={k:audit_leakage(h1,h2,v,hx,mid,preds[k])for k,v in geoms.items()}
        for k,v in geoms.items():
            a=audits[k]
            geometry.append(dict(seed=meta["seed"],device=meta["source"],rank=rank,arm=k,
                source_prediction_commitment=commitment,chain_map_bytes=budget,fit1_groups=len(h1.fit_groups),
                fit2_groups=len(h2.fit_groups),fit_total_rows=len(public["fit1_g"])+len(public["fit2_g"]),
                hop1_map_digest=h1.model.digest,hop2_map_digest=h2.model.digest,
                fit1_ms=h1.fit_ms,fit2_ms=h2.fit_ms,geometry_ms=geo_ms[k],held_source_prediction_ms=pred_ms[k],
                direct_setup_ms=direct["setup_ms"],direct_fit_ms=direct["fit_ms"],direct_held_prediction_ms=direct_pred_ms,
                hkb_calls=0,hop1_stable_support=h1.stable_support,
                hop2_stable_support=h2.stable_support,decomposition_error=a["decomposition_error"],
                exact_null_audit_residual=a["null_effect_residual"],**geometry_dict(v)))
        for activity in sorted(set(public["held_act"])):
            mask=public["held_act"]==activity;scope="known"if activity in meta["known_activities"]else "held_activity"
            hh=hy[mask];gheld=public["held_g"][mask]
            cmasks={k:public[k+"_act"]==activity for k in ("cal1","cal2","cal_chain","cal_direct")}
            common=dict(seed=meta["seed"],device=meta["source"],rank=rank,activity=str(activity),scope=scope,
                        held_rows=len(gheld),source_prediction_commitment=commitment,chain_map_bytes=budget,
                        cal1_rows=int(cmasks["cal1"].sum()),cal2_rows=int(cmasks["cal2"].sum()),
                        cal_chain_rows=int(cmasks["cal_chain"].sum()),cal_direct_rows=int(cmasks["cal_direct"].sum()),
                        execution_permitted=False)
            for name,v in geoms.items():
                p=preds[name];a=audits[name]
                c1=cmasks["cal1"];c2=cmasks["cal2"];cc=cmasks["cal_chain"]
                e1=_hop_cal(h1,v.R1,v.V1,public["cal1_x"][c1],public["cal1_y"][c1])
                e2=_hop_cal(h2,v.R2,v.V2,public["cal2_x"][c2],public["cal2_y"][c2])
                q1=_qualified(e1,public["cal1_g"][c1],3);q2=_qualified(e2,public["cal2_g"][c2],3)
                # Full fill remains diagnostic only, never qualified.
                full_error=_rms((p["naive_fill_diagnostic"][mask]-hh)/direct["ys"])
                if v.exact_rank:
                    pc=predict_chain(h1,h2,v,public["cal_chain_x"][cc])["exact_overlap"]
                    yc=(public["cal_chain_y"][cc]-h2.ym)/h2.ys
                    ce=_rms(pc-(yc-h2.model.origin)@v.target_basis.T)
                    yt=(hh-h2.ym)/h2.ys
                    he=_rms(p["exact_overlap"][mask]-(yt-h2.model.origin)@v.target_basis.T)
                    passed=q1 and q2 and _qualified(ce,public["cal_chain_g"][cc],3)
                    status="exact_partial_candidate_only"if passed else "cal_refused_no_retry"
                    projected=float(np.mean(he));correct=int(np.sum(he<=1.5))if passed else 0
                else:
                    status="no_exact_downstream_overlap";passed=False;projected=None;correct=0
                rows.append(dict(**common,arm=name+"_chain",status=status,hop1_cal=q1,hop2_cal=q2,
                    exact_rank=v.exact_rank,served=len(hh)if passed else 0,correct=correct,
                    held_projected_rms=projected,naive_fill_rms=float(np.mean(full_error)),
                    unknown_leakage_rms=float(np.mean(_rms(a["unknown_effect"][mask])))if a["unknown_effect"].shape[1]else None,
                    known_prediction_delta_rms=float(np.mean(_rms(a["known_effect"][mask])))if a["known_effect"].shape[1]else None,
                    downstream_delta_rms=float(np.mean(_rms(a["difference"][mask])))if a["difference"].shape[1]else None))
            for name,(mem,fn,low)in direct["maps"].items():
                assert mem<=budget
                c=cmasks["cal_direct"];pred=fn(public["cal_direct_x"][c])
                # Direct full/mean are full diagnostic targets; direct
                # lowrank gets projected CAL and projected HELD only.
                if low is None:
                    ce=_rms((pred-public["cal_direct_y"][c])/direct["ys"])
                    he=_rms((direct_pred[name][mask]-hh)/direct["ys"]);rr=len(direct["ys"])
                else:
                    ce=_rms(((pred-public["cal_direct_y"][c])/direct["ys"])@low.Q.T)
                    he=_rms(((direct_pred[name][mask]-hh)/direct["ys"])@low.Q.T);rr=low.effective_rank
                passed=_qualified(ce,public["cal_direct_g"][c],6)
                rows.append(dict(**common,arm=name,status="numeric_candidate_only"if passed else "cal_refused_no_retry",
                    map_bytes=mem,exact_rank=rr,served=len(hh)if passed else 0,correct=int(np.sum(he<=1.5))if passed else 0,
                    held_projected_rms=float(np.mean(he)),naive_fill_rms=float(np.mean(_rms((direct_pred[name][mask]-hh)/direct["ys"]))),
                    unknown_leakage_rms=None,known_prediction_delta_rms=None,downstream_delta_rms=None))
    return rows,geometry

def summarize(rows):
    out=[]
    key=lambda r:(r["device"],r["rank"],r["scope"],r["arm"])
    for k in sorted(set(map(key,rows))):
        rr=[r for r in rows if key(r)==k]
        def avg(name):
            a=[r for r in rr if r.get(name)is not None]
            return None if not a else sum(r[name]*r["held_rows"]for r in a)/sum(r["held_rows"]for r in a)
        out.append(dict(device=k[0],rank=k[1],scope=k[2],arm=k[3],panels=len(rr),held=sum(r["held_rows"]for r in rr),
            served=sum(r["served"]for r in rr),correct=sum(r["correct"]for r in rr),
            exact_rank_zero=sum(r["exact_rank"]==0 for r in rr),
            both_hop_cal=sum(r.get("hop1_cal",False)and r.get("hop2_cal",False)for r in rr),
            naive_fill_rms=avg("naive_fill_rms"),held_projected_rms=avg("held_projected_rms"),
            unknown_leakage_rms=avg("unknown_leakage_rms"),known_prediction_delta_rms=avg("known_prediction_delta_rms"),
            downstream_delta_rms=avg("downstream_delta_rms")))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shards",type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.shards/"manifest.json").read_bytes())
    if manifest["version"]!="goa.wisdm-chain-shards.v1"or manifest["descriptor_sha"]!=DESCRIPTOR_SHA:raise ValueError("pinned manifest")
    rows=[];geoms=[]
    for meta in manifest["cases"]:
        public_path=a.shards/meta["public"]
        if file_hash(public_path)!=meta["public_sha"]:raise ValueError("public shard SHA")
        with np.load(public_path,allow_pickle=False) as z:public={k:z[k]for k in z.files}
        arms,commitment=prepare_predictions(public,meta)
        # No audit hash/read/open before both rank arms' source prediction.
        audit_path=a.shards/meta["audit"]
        if file_hash(audit_path)!=meta["audit_sha"]:raise ValueError("audit shard SHA")
        with np.load(audit_path,allow_pickle=False) as z:audit={k:z[k]for k in z.files}
        rr,gg=evaluate(public,audit,meta,arms,commitment);rows.extend(rr);geoms.extend(gg)
        print(f'{meta["seed"]} {meta["source"]} committed then audited',file=__import__("sys").stderr,flush=True)
    print(json.dumps(dict(version="goa.wisdm-chain-complement.v1",descriptor_sha=manifest["descriptor_sha"],
        source_shard_manifest=manifest,geometry=geoms,rows=rows,summary=summarize(rows)),
        sort_keys=True,indent=2,allow_nan=False))
