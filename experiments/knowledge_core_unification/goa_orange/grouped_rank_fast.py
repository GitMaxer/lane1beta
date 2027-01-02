"""Experimental group-deleted sufficient statistics for reduced-rank ridge.

Positive-lambda private CV solves the equivalent regularized-Gram whitened
objective; held group error from second moments + ordered rank-prefix
contributions. Lambda=0 retains exact weighted-design path. Approximate
losses select only a provisional family. Re-score every selected fraction
with original weighted-design arithmetic and per-row errors before exposing
exact FIT scores/maps. Near spectral/score/compact boundaries fall back
to the original already strong CSA09 selector. No HKB source permission
or native changes. Empirical numeric parity, not a formal error interval.
"""
from __future__ import annotations

from dataclasses import dataclass,field
import numpy as np
from .reduced_rank_interspace import (
    FRACTIONS,RankSelection,_arrays,_check_rank_policy,_fit_family_arrays,
    fit_family)
from .rank_selection_fast import select_rank_family_fast,_raw,_basis_guard

@dataclass(frozen=True)
class GroupedRankSelection:
    selection:RankSelection
    fallback_reason:str|None
    group_stats:int
    gram_eigensystems:int
    private_positive_svds:int
    private_zero_folds:int
    exact_rescore_folds:int
    exact_rescore_fractions:int
    logical_workspace_bytes:int
    max_selected_score_delta:float
    execution_permitted:bool=field(default=False,init=False)

def select_grouped_rank_fast(X,Y,groups,*,ranks=(2,4,6),fractions=FRACTIONS,
                             kind="ridge",max_workspace_bytes=16<<20):
    x,y,g=_arrays(X,Y,groups)
    _check_rank_policy(x,y,ranks,fractions,kind)
    unique,idx,count=np.unique(g,return_inverse=True,return_counts=True)
    n=len(unique);ds=x.shape[1];dt=y.shape[1]
    if n<3 or type(max_workspace_bytes)is not int or max_workspace_bytes<0:
        raise ValueError("group FIT support and workspace")
    gs=es=ps=zs=rf=rc=workspace=0;delta=0.
    def fallback(reason):
        exact=select_rank_family_fast(x,y,g,ranks=ranks,fractions=fractions,kind=kind).selection
        return GroupedRankSelection(exact,reason,gs,es,ps,zs,rf,rc,workspace,delta)
    if kind!="ridge":return fallback("isometry_reference")
    if len(g)==n:return fallback("single_row_reference")
    positive=tuple(f for f in fractions if f>0)
    if not positive:return fallback("zero_only_reference")
    cost=8*(4*len(g)*(ds+dt)+n*(4*ds*ds+4*ds*dt+6*ds+6*dt+4)+
            4*ds*ds+8*ds*dt+4*dt*dt+n*len(ranks)*len(fractions))
    if cost>max_workspace_bytes:return fallback("workspace")
    try:
        workspace=cost
        # Same group-balanced global centering as previous selector; fold
        # means remove the omitted group. Only temporary numeric origin.
        from .reduced_rank_interspace import _group_weights
        w=_group_weights(g);x0=w@x;y0=w@y
        A=x-x0;B=y-y0
        if np.max(abs(x))>1.e7*max(1.,np.max(abs(A)))or np.max(abs(y))>1.e7*max(1.,np.max(abs(B))):
            return fallback("offset_condition")
        parts=[];mx=[];my=[];G=[];C=[];T=[]
        for i in range(n):
            pos=np.flatnonzero(idx==i);parts.append(pos);a,b=A[pos],B[pos];ni=len(pos)
            mx.append(a.mean(0));my.append(b.mean(0));G.append(a.T@a/ni);C.append(a.T@b/ni)
            T.append(np.sum(b*b)/ni);gs+=1
        mx,my,G,C,T=map(np.asarray,(mx,my,G,C,T))
        xm=(mx.sum(0)-mx)/(n-1);ym=(my.sum(0)-my)/(n-1)
        gram=(G.sum(0)-G)/(n-1)-xm[:,:,None]*xm[:,None,:]
        cross=(C.sum(0)-C)/(n-1)-xm[:,:,None]*ym[:,None,:]
        trace=np.trace(gram,axis1=1,axis2=2);scale=trace/ds
        cancel=float(np.max(np.trace(G,axis1=1,axis2=2))/max(1e-300,float(np.min(trace))))
        if np.any(scale<1e-14)or not np.isfinite(cancel)or cancel>1.e6:return fallback("deleted_group_condition")
        ev,U=np.linalg.eigh(gram);es+=n
        if np.any(ev[:,0]<-1e-10*np.maximum(trace,1.)):return fallback("gram_condition")
        # Score guard also depends on deleted-group subtraction, smallest
        # allowed ridge shift and dimensionality. Large variance or singular
        # truncation ambiguity must take strict reference.
        guard_factor=max(1e-10,4096*np.finfo(float).eps*ds/min(positive)*max(1.,cancel))
        losses={(k,f):[]for k in ranks for f in fractions}
        for i,pos in enumerate(parts):
            keep=idx!=i
            if 0. in fractions:
                fx,fy,fg=_arrays(x[keep],y[keep],g[keep])
                zero=_fit_family_arrays(fx,fy,fg,ranks,(0.,),kind,_raw,_basis_guard);zs+=1
                for key,(P,Q,t)in zero.items():
                    losses[key].append(float(np.mean(((x[pos]@P)@Q+t-y[pos])**2)))
            # Held moments relative to the fold origin, formed directly
            # from that omitted group's sufficient statistics.
            hg=G[i]-np.outer(mx[i],xm[i])-np.outer(xm[i],mx[i])+np.outer(xm[i],xm[i])
            hc=C[i]-np.outer(mx[i],ym[i])-np.outer(xm[i],my[i])+np.outer(xm[i],ym[i])
            hy=float(T[i]-2*my[i]@ym[i]+ym[i]@ym[i])
            rhs=U[i].T@cross[i]
            for f in positive:
                den=ev[i]+f*scale[i]
                if np.any(den<=0)or not np.isfinite(den).all():return fallback("ridge_condition")
                root=np.sqrt(den);Z=rhs/root[:,None]
                Uz,S,Vz=np.linalg.svd(Z,full_matrices=False);ps+=1
                effective=int(np.sum(S>1e-12*S[0]))if S[0]>1e-14 else 0
                maxrank=min(max(ranks),effective)
                # Same singular cluster can produce an arbitrary truncated
                # subspace; do not score a different basis as exact data.
                for k in ranks:
                    if k<effective and S[k-1]-S[k]<=guard_factor*max(1e-12,S[0]):
                        return fallback("singular_rank_gap")
                P=(U[i]/root)@(Uz[:,:maxrank]*S[:maxrank]);Q=Vz[:maxrank]
                _basis_guard(None,Q)
                if not np.isfinite(P).all():return fallback("invalid_private_factor")
                # Orthogonal target row-space makes quadratic contribution
                # separable by component. Rank k is direct prefix sum.
                atoms=np.sum(P*(hg@P),axis=0)-2*np.sum((P.T@hc)*Q,axis=1)
                pref=np.r_[0.,np.cumsum(atoms)]
                for k in ranks:
                    e=float((hy+pref[min(k,effective)])/dt)
                    if e<-guard_factor*max(1.,abs(hy)):return fallback("loss_cancellation")
                    losses[k,f].append(max(0.,e))
        if not all(np.isfinite(v).all()for v in losses.values()):return fallback("nonfinite_private_loss")
        def summarize(ls,chosen=None):
            best_f={};rows=[]
            for k in ranks:
                values=np.asarray([np.mean(ls[k,f])for f in fractions]) if chosen is None else None
                if chosen is None:
                    s=np.sort(values)
                    if len(s)>1 and s[1]-s[0]<=guard_factor*max(1.,float(np.max(abs(s)))):
                        return None,None
                    f=fractions[int(np.argmin(values))]
                else:f=chosen[k]
                best_f[k]=f;a=np.asarray(ls[k,f])
                rows.append((k,float(f),float(np.mean(a)),float(np.std(a,ddof=1)/np.sqrt(len(a)))))
            return best_f,rows
        best_f,approx=summarize(losses)
        if best_f is None:return fallback("near_lambda_tie")
        def decision(rows):
            arr=np.sort(np.asarray([r[2]for r in rows]))
            tol=guard_factor*max(1.,float(np.max(abs(arr))))
            if len(arr)>1 and arr[1]-arr[0]<=tol:return None,None
            best=min(rows,key=lambda r:(r[2],r[0]));boundary=best[2]+best[3]
            if any(abs(r[2]-boundary)<=tol for r in rows):return None,None
            compact=min((r for r in rows if r[2]<=boundary),key=lambda r:r[0])
            return best[0],compact[0]
        provisional=decision(approx)
        if provisional[0]is None:return fallback("near_rank_or_compact_boundary")
        selected=tuple(sorted(set(best_f.values())))
        exact_losses={(k,best_f[k]):[]for k in ranks}
        # Exact selected fractions rescored from the original weighted
        # design. This is essential: receipt scores are bitwise original,
        # not rounded moment approximations. It costs a second fold pass.
        for i,pos in enumerate(parts):
            keep=idx!=i;fx,fy,fg=_arrays(x[keep],y[keep],g[keep])
            maps=_fit_family_arrays(fx,fy,fg,ranks,selected,kind,_raw,_basis_guard)
            rf+=1;rc+=len(selected)
            for k in ranks:
                key=k,best_f[k];P,Q,t=maps[key]
                exact_losses[key].append(float(np.mean(((x[pos]@P)@Q+t-y[pos])**2)))
        _,scored=summarize(exact_losses,best_f)
        delta=max(float(np.max(abs(np.asarray(exact_losses[key])-losses[key]))) for key in exact_losses)
        mag=max(1.,max(max(abs(np.asarray(v)))for v in exact_losses.values()))
        if delta>guard_factor*mag or decision(scored)!=provisional:return fallback("exact_rescore_disagreement")
        final=fit_family(x,y,g,ranks=ranks,fractions=selected,kind=kind)
        maps=tuple(final[k,best_f[k]]for k in ranks);byrank={m.requested_rank:m for m in maps}
        out=RankSelection(maps,byrank[provisional[0]],byrank[provisional[1]],tuple(scored),n)
        return GroupedRankSelection(out,None,gs,es,ps,zs,rf,rc,workspace,delta)
    except (ValueError,np.linalg.LinAlgError,ArithmeticError):
        return fallback("invalid_private_candidate")
