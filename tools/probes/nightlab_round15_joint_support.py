"""Offline compact support-bound diagnostic; no live update or optimizer wiring.

A final update must satisfy global Frobenius radius, per-column chord
radii, and final column norm ceilings simultaneously. Any fixed
nonnegative margin witness gives a necessary support inequality.
Numerical floating-point bounds, not interval proofs or SNN reachability.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from tools.probes.sll_margin_certificate import margin_infeasibility_witness
from tools.probes.sll_minimal_intervention import minimal_intervention
from ziwago.organism.trainer_handoff import data_sha256


def radius_box_support(norms, caps, radius):
    """Support of product of chord balls intersected with Frobenius ball."""
    a=np.asarray(norms,dtype=np.float64);caps=np.asarray(caps,dtype=np.float64)
    if a.ndim!=1 or caps.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(caps).all() or np.any(a<0) or np.any(caps<0) or not math.isfinite(radius) or radius<0:
        raise ValueError("invalid bounded support geometry")
    free=(a>0)&(caps>0);t=np.zeros_like(a);remain=radius**2
    if not math.isfinite(remain):raise ValueError("invalid radius square")
    if float(caps[free]@caps[free])<=remain:
        t[free]=caps[free]
    else:
        while free.any():
            den=float(a[free]@a[free])
            if den<=0:break
            scale=math.sqrt(max(0.,remain)/den)
            sat=free&(scale*a>=caps)
            if not sat.any():
                t[free]=scale*a[free];break
            t[sat]=caps[sat];remain-=float(caps[sat]@caps[sat]);free[sat]=False
    if not np.isfinite(t).all():raise ValueError("nonfinite joint support")
    return float(a@t),t


def lens_support(g,w,chord,final):
    """One exact Euclidean two-ball support, with numerical branch guard."""
    g=np.asarray(g,dtype=np.float64);w=np.asarray(w,dtype=np.float64)
    if g.ndim!=1 or w.shape!=g.shape or not np.isfinite(g).all() or not np.isfinite(w).all() or not math.isfinite(chord) or not math.isfinite(final) or min(chord,final)<0:
        raise ValueError("invalid lens geometry")
    gn=float(np.linalg.norm(g));wn=float(np.linalg.norm(w))
    # Require source already inside the final ceiling, so delta=0 feasible.
    if not math.isfinite(gn+wn) or wn>final+1e-12*max(1.,wn,final):raise ValueError("source outside final cap")
    if gn==0 or chord==0:return 0.,"zero"
    if wn==0:return min(chord,final)*gn,"concentric"
    direction=g/gn
    # Guard around switching boundaries: independent support upper bound
    # remains valid even when branch calculation is numerically ambiguous.
    independent=min(chord*gn,final*gn-float(g@w))
    tol=1e-12*max(1.,wn,chord,final)
    first_dist=float(np.linalg.norm(w+chord*direction))
    second_dist=float(np.linalg.norm(final*direction-w))
    if first_dist<=final-tol:
        return chord*gn,"chord"
    if second_dist<=chord-tol:
        return final*gn-float(g@w),"final"
    if abs(first_dist-final)<=tol or abs(second_dist-chord)<=tol:
        return independent,"boundary_upper"
    along=(final**2-wn**2-chord**2)/(2*wn)
    if abs(along)>chord or abs(abs(along)-chord)<=tol:
        return independent,"boundary_upper"
    u=w/wn; parallel=float(g@u);perp=float(np.linalg.norm(g-parallel*u))
    # On the intersection of both active boundaries.
    value=parallel*along+perp*math.sqrt(max(0.,chord**2-along**2))
    if not math.isfinite(value) or value< -1e-10*max(1.,independent):
        return independent,"numeric_fallback"
    return min(independent,max(0.,value)),"intersection"


def support_bounds(g,w,caps,radius,final=1.00022):
    g=np.asarray(g,dtype=np.float64);w=np.asarray(w,dtype=np.float64);caps=np.asarray(caps,dtype=np.float64)
    if g.ndim!=2 or w.shape!=g.shape or caps.shape!=(len(g),):
        raise ValueError("expected selected-column [C,D] geometry")
    norms=np.linalg.norm(g,axis=1)
    box,t=radius_box_support(norms,caps,radius)
    each=[lens_support(a,b,r,final) for a,b,r in zip(g,w,caps)]
    values=dict(frobenius=float(radius*np.linalg.norm(g)),
                final_column_ball=float(final*norms.sum()-np.sum(g*w)),
                independent_chord=float(norms@caps),joint_global_chord=box,
                per_column_lens=sum(v for v,_ in each))
    if not all(math.isfinite(v) for v in values.values()):raise ValueError("support arithmetic overflow")
    return values,t,[kind for _,kind in each]


def witness_eval(features,projector,pos,target,foil,margin,lam,radius,column_chord):
    X=np.asarray(features,dtype=np.float64);W=np.asarray(projector,dtype=np.float64).T
    pos=np.asarray(pos,dtype=int);target=np.asarray(target,dtype=int);foil=np.asarray(foil,dtype=int);lam=np.asarray(lam,dtype=np.float64)
    if lam.shape!=pos.shape or np.any(lam<0) or not np.isfinite(lam).all() or not np.isclose(lam.sum(),1.,atol=1e-12,rtol=0):
        raise ValueError("invalid nonnegative simplex witness")
    lam=lam/lam.sum()
    x=X[pos];base=np.einsum('ij,ij->i',x,W[target]-W[foil])
    deficit=np.asarray(margin,dtype=np.float64)-base
    b=float(lam@deficit)
    G=np.zeros_like(W);np.add.at(G,target,lam[:,None]*x);np.add.at(G,foil,-lam[:,None]*x)
    caps=np.full(len(W),float(column_chord))
    # Native zero columns are fixed (no awakening); zero support/coordinates
    # remain unchanged in both relaxed and materialized arms.
    fixed=np.linalg.norm(W,axis=1)==0
    G[fixed]=0.;caps[fixed]=0.
    bounds,allocation,branches=support_bounds(G,W,caps,radius)
    old=min(bounds['frobenius'],bounds['final_column_ball'])
    new=min(bounds.values())
    scale=max(1.,float(lam@np.abs(deficit)),abs(b),*(abs(x) for x in bounds.values()),
              float(np.linalg.norm(G)*radius))
    guard=1e-9+1e-8*scale
    # Invert the monotone outer support bound for a conservative necessary
    # global radius under fixed per-column chord ceilings. Non-certification
    # is inconclusive; never denotes feasibility.
    cap_radius=float(np.linalg.norm(caps))
    full_bound=min(support_bounds(G,W,caps,cap_radius)[0].values())
    if b-full_bound>guard:
        lower=None;chord_excluded=True
    else:
        lo,hi=0.,cap_radius
        for _ in range(40):
            mid=(lo+hi)/2
            bound=min(support_bounds(G,W,caps,mid)[0].values())
            if b-bound>guard:lo=mid
            else:hi=mid
        lower=lo;chord_excluded=False
    elementary_lower=max(0.,(b-guard)/float(np.linalg.norm(G))) if np.linalg.norm(G)>0 else None
    return dict(radius=radius,column_chord=column_chord,required_weighted_delta=b,
                supports=bounds,old_support=old,new_support=new,guard=guard,
                old_excluded=b-old>guard,joint_excluded=b-new>guard,
                necessary_radius_lower=lower,elementary_radius_lower=elementary_lower,
                excluded_for_all_global_radii_under_chord=chord_excluded,
                allocation_l2=float(np.linalg.norm(allocation)),allocation_max=float(allocation.max(initial=0)),
                lens_branches={k:branches.count(k) for k in sorted(set(branches))})


def actual(seed):
    from tools.probes.nightlab_round13_teacher_alignment import owner,cases,capture,WORDS,EOS,VOCAB
    core=owner(seed);anchor=data_sha256(core.export_runtime_state())
    try:
        W=core.spiking_language_loop.w_projector.detach().cpu().clone().numpy()
        records=[];reads=[];targets=[]
        for c in cases():
            rows,out,_=capture(core,c,False)
            assert all(r['eventful'] for r in rows)
            for i,r in enumerate(rows):
                reads.append(r['read'].numpy().copy())
                targets.append(WORDS[c.response] if i==0 else EOS)
                records.append(dict(family=c.family,split=c.split,position=i,read_sha=data_sha256(r['read']),score_sha=data_sha256(r['logits']),physical_sha=r['physical_sha'],target=targets[-1],native_ticks=out['physical_ticks'] if i==0 else 0))
            assert data_sha256(core.export_runtime_state())==anchor
        X=np.array(reads);y=np.array(targets);gamma=.02
        train=np.array([i for i,r in enumerate(records) if r['split']=='train'])
        dev=np.array([i for i,r in enumerate(records) if r['split']=='dev'])
        pos=np.repeat(train,VOCAB-1);t=np.repeat(y[train],VOCAB-1)
        f=np.array([i for j in train for i in range(VOCAB) if i!=y[j]])
        caps=(.1,.25,.5);radii=(.5,1.,2.)
        grid=[]
        for R in radii:
            old=margin_infeasibility_witness(X,W,pos,t,f,gamma,radius=R,column_norm_cap=1.00022,iterations=24)
            lam=old['witness']['lambda']
            for cap in caps:
                d=witness_eval(X,W,pos,t,f,gamma,lam,R,cap)
                d['prior_certificate_status']=old['status']
                d['lambda_sha']=data_sha256(torch.tensor(lam,dtype=torch.float64))
                grid.append(d)
        # Deterministic strongest *training* deficit singleton. A valid
        # nonnegative witness need not be the old search's best coefficient
        # vector for a different support set. Keep the prior grid above,
        # report this separate full-train-constraint certificate.
        xd=X[pos].astype(np.float64);wd=W.astype(np.float64)
        deficit=gamma-np.einsum('ij,ij->i',xd,wd[:,t].T-wd[:,f].T)
        j=int(np.argmax(deficit));onehot=np.zeros(len(pos));onehot[j]=1.
        singleton=[]
        for cap in (.025,.05,.1,.25,.5):
            d=witness_eval(X,W,pos,t,f,gamma,onehot,2.,cap)
            d['witness_position']=int(pos[j]);d['witness_target']=int(t[j]);d['witness_foil']=int(f[j])
            singleton.append(d)
        # One controlled actual train position, all actual competing columns,
        # not fit on dev. Search from existing offline tool, then independent
        # materialized cap/full-vocab verification if it yields a patch.
        row=train[0];foils=np.array([i for i in range(VOCAB) if i!=y[row]])
        p=np.full(len(foils),row);tt=np.full(len(foils),y[row])
        report=minimal_intervention(X,W,p,tt,foils,gamma,radius=2.,sweeps=48,outer_steps=8)
        candidate=report.pop('candidate',None)
        witness=dict(status=report['status'],lower=report['minimum_delta_lower_bound'],upper=report['minimum_delta_upper_bound'])
        if candidate is not None:
            v=W.copy();v[:,candidate['column_indices']]=candidate['values']
            d=(v-W).astype(np.float64);column=np.linalg.norm(d,axis=0)
            s=X@v
            full_margin=float(s[row,y[row]]-np.max(np.delete(s[row],y[row])))
            score_native=torch.from_numpy(X[row])@torch.from_numpy(v)
            native_margin=float(score_native[y[row]]-torch.cat((score_native[:y[row]],score_native[y[row]+1:])).max())
            score64=X[row].astype(np.float64)@v.astype(np.float64)
            margin64=float(score64[y[row]]-np.max(np.delete(score64,y[row])))
            cap=float(column.max())
            actual_norm=float(np.linalg.norm(d))
            dev_top=int((s[dev].argmax(1)==y[dev]).sum())
            # Independent feasible witness only if all actual materialized
            # constraints, final native norm and chord cap are satisfied.
            ceiling=float(np.linalg.norm(v.astype(np.float64),axis=0).max())
            accepted=(min(full_margin,native_margin,margin64)>=gamma and cap<=.5 and actual_norm<=2. and ceiling<=1.00022)
            witness.update(all_vocabulary_materialized_margin=full_margin,native_dtype_torch_dot_margin=native_margin,fp64_materialized_margin=margin64,actual_delta=actual_norm,
                max_column_delta=cap,final_column_norm_max=ceiling,within_declared_caps=accepted,
                frozen_dev_top1=dev_top,dev_positions=len(dev),materialized_sha=data_sha256(torch.from_numpy(v)))
            # Independent necessity bound on same feasible single row and cap.
            one=margin_infeasibility_witness(X,W,p,tt,foils,gamma,radius=2.,column_norm_cap=1.00022,iterations=24)
            e=witness_eval(X,W,p,tt,foils,gamma,one['witness']['lambda'],2.,.5)
            if accepted:
                assert not e['joint_excluded'] and e['necessary_radius_lower'] is not None and e['necessary_radius_lower']<=actual_norm+1e-7
            witness['independent_cap_bound']=e
        assert data_sha256(core.export_runtime_state())==anchor
        return dict(seed=seed,anchor=anchor,restored=data_sha256(core.export_runtime_state()),records=records,train_constraints=len(pos),gamma=gamma,
            actual_native_physical_ticks=sum(r['native_ticks'] for r in records),
            native_source_projector_sha=data_sha256(torch.from_numpy(W)),grid=grid,strongest_training_singleton=singleton,
            controlled_single_row_witness=witness,source_mutated=False,release_permitted=False)
    finally:core.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,nargs='+',default=[19,23]);a=p.parse_args()
    torch.set_num_threads(1)
    def json_scalar(v):
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    print(json.dumps(dict(scope='Offline joint chord and final-column support bounds on actual native frozen CPU traces',studies=[actual(s) for s in a.seed]),sort_keys=True,allow_nan=False,default=json_scalar))
