"""Full registered-vocabulary constraint generation on frozen native SLL features.

Cache the exact baseline top-K competitors: if a patch touches at most K-1
columns, a surviving top-K competitor is the best unchanged competitor.
Only touched columns are rescored in intermediate rounds. No rank claim for
failed rows. A proposed complete solution is independently scanned against
every vocabulary column before it can be returned. No native installation.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
from tools.probes.sll_margin_certificate import _indices, _limit
from tools.probes.sll_minimal_intervention import minimal_intervention, _native_problem, _lower_bound, _NORM_ATOL, _NORM_RTOL


class ColumnSource:
    """Frozen CPU array or detached native tensor, read-only by convention."""
    def __init__(self, value):
        if isinstance(value, np.ndarray):
            self.array=value;self.tensor=None;self.dtype=value.dtype
        else:
            import torch
            if not isinstance(value,torch.Tensor) or value.dtype not in (torch.float32,torch.float64):
                raise ValueError('Expected native float32/64 projector')
            self.array=None;self.tensor=value.detach();self.dtype=np.dtype('float32' if value.dtype==torch.float32 else 'float64')
        self.shape=tuple(value.shape)
        if self.dtype not in (np.dtype('float32'),np.dtype('float64')) or len(self.shape)!=2 or self.shape[0]<1 or self.shape[1]<2:
            raise ValueError('Expected floating projector [D,V]')

    def block(self,lo,hi):
        return self.array[:,lo:hi] if self.array is not None else self.tensor[:,lo:hi].cpu().numpy()

    def take(self,columns):
        if self.array is not None:
            return self.array[:,columns]
        import torch
        return self.tensor.index_select(1,torch.as_tensor(columns,device=self.tensor.device,dtype=torch.long)).cpu().numpy()


def _problem(features,projector,targets,required_margin,radius,mutable_columns,protected_basis,protected_radius,chunk):
    src=projector if isinstance(projector,ColumnSource) else ColumnSource(projector)
    x=np.asarray(features,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=src.shape[0] or not 1<=len(x)<=1024 or not np.isfinite(x).all():
        raise ValueError('Require 1..1024 finite captured feature rows')
    y=_indices(targets,src.shape[1],'target')
    r=np.asarray(required_margin,dtype=np.float64)
    if r.ndim==0:r=np.full(len(x),r)
    if y.shape!=(len(x),) or r.shape!=y.shape or not np.isfinite(r).all() or np.any(r<=0):
        raise ValueError('Strictly positive target margin required per row')
    rho=_limit(radius,'radius')
    mask=np.ones(src.shape[1],dtype=bool) if mutable_columns is None else np.asarray(mutable_columns)
    if mask.dtype!=np.bool_ or mask.shape!=(src.shape[1],):raise ValueError('Invalid native mutable mask')
    q=None if protected_basis is None else np.asarray(protected_basis,dtype=np.float64)
    if q is None:
        if protected_radius is not None:raise ValueError('Protected radius requires basis')
        eps=None
    else:
        if (q.ndim!=2 or q.shape[0]!=x.shape[1] or not 1<=q.shape[1]<=q.shape[0] or not np.isfinite(q).all()
                or not np.allclose(q.T@q,np.eye(q.shape[1]),rtol=0,atol=1e-10)):
            raise ValueError('Invalid protected basis')
        eps=_limit(protected_radius,'protected radius')
    if type(chunk) is not int or not 1<=chunk<=8192:raise ValueError('chunk must be 1..8192')
    return src,x,y,r,rho,mask,q,eps


def _patch(src,patch,rho,mask,q,eps):
    if patch is None:return np.empty(0,dtype=np.intp),np.empty((src.shape[0],0),dtype=src.dtype),0.,0.
    cols=_indices(patch['column_indices'],src.shape[1],'patch column')
    if not len(cols) or not np.array_equal(cols,np.unique(cols)):
        raise ValueError('Patch columns must be unique and sorted')
    v=np.asarray(patch['values']);old=src.take(cols)
    if v.shape!=old.shape or v.dtype!=src.dtype or not np.isfinite(v).all() or not np.isfinite(old).all():
        raise ValueError('Invalid native-dtype patch')
    orig_norm=np.linalg.norm(old.astype(np.float64),axis=0);nonzero=orig_norm>0
    if not np.isclose(orig_norm[nonzero],1.,rtol=_NORM_RTOL,atol=_NORM_ATOL).all():raise ValueError('Invalid source norm')
    allowed=mask[cols]&nonzero
    if v[:,~allowed].tobytes()!=old[:,~allowed].tobytes():raise ValueError('Frozen/zero column changed')
    final_norm=np.linalg.norm(v.astype(np.float64),axis=0)
    if not np.isclose(final_norm[allowed],1.,rtol=_NORM_RTOL,atol=_NORM_ATOL).all():raise ValueError('Invalid final norm')
    delta=v.astype(np.float64)-old.astype(np.float64);norm=float(np.linalg.norm(delta));drift=0. if q is None else float(np.linalg.norm(q.T@delta))
    if not math.isfinite(norm) or not math.isfinite(drift) or norm>rho or (q is not None and drift>eps):raise ValueError('Patch exceeds final update/protection budget')
    # Keep only actually touched columns (including a bitwise signed-zero change).
    touched=np.any(np.ascontiguousarray(v.T).view(np.uint8)!=np.ascontiguousarray(old.T).view(np.uint8),axis=1)
    return cols[touched],v[:,touched],norm,drift


def _target_scores(src,x,y,cols,values):
    unique,inv=np.unique(y,return_inverse=True)
    w=src.take(unique).astype(np.float64,copy=True)
    if len(cols):
        overlap,ii,jj=np.intersect1d(unique,cols,return_indices=True)
        w[:,ii]=values[:,jj]
    scores=np.einsum('ij,ij->i',x,w[:,inv].T)
    if not np.isfinite(scores).all():raise ValueError('Nonfinite target score')
    return scores


def _scan(src,x,y,chunk,cols,values,frontier_size,*,return_amax=False):
    """Exact streaming top-K (target excluded), stable vocabulary-order ties."""
    m=len(x);k=frontier_size;amax=0.
    top=np.empty((m,0),dtype=np.float64);ids=np.empty((m,0),dtype=np.int64)
    for lo in range(0,src.shape[1],chunk):
        hi=min(src.shape[1],lo+chunk)
        w=src.block(lo,hi).astype(np.float64,copy=True)
        if not np.isfinite(w).all():raise ValueError('Nonfinite full-vocabulary source column')
        start,end=np.searchsorted(cols,[lo,hi]);w[:,cols[start:end]-lo]=values[:,start:end]
        if return_amax:amax=max(amax,float(np.max(np.abs(w))))
        scores=x@w
        if not np.isfinite(scores).all():raise ValueError('Nonfinite full-vocabulary score')
        hit=(y>=lo)&(y<hi);scores[np.flatnonzero(hit),y[hit]-lo]=-np.inf
        all_scores=np.concatenate([top,scores],axis=1)
        all_ids=np.concatenate([ids,np.broadcast_to(np.arange(lo,hi),(m,hi-lo))],axis=1)
        # Previous ties have lower column numbers than this new chunk.
        order=(np.argmax(all_scores,axis=1)[:,None] if k==1 else
               np.argsort(-all_scores,axis=1,kind='stable')[:,:k])
        top=np.take_along_axis(all_scores,order,axis=1);ids=np.take_along_axis(all_ids,order,axis=1)
    if not np.isfinite(top).all():raise ValueError('Incomplete competitor frontier')
    return (top,ids,amax) if return_amax else (top,ids)


def _frontier_scores(src,x,y,frontier,cols,values):
    top,ids=frontier
    # A complete frontier is also sufficient when all columns are touched.
    if top.shape[1]<src.shape[1]-1 and len(cols)>=top.shape[1]:
        raise ValueError('Patch exceeds cached competitor frontier guarantee')
    excluded=np.isin(ids,cols);survive=np.where(excluded,-np.inf,top)
    first=np.argmax(survive,axis=1);row=np.arange(len(x))
    best=survive[row,first];rival=ids[row,first].copy()
    if len(cols):
        changed=x@values.astype(np.float64)
        if not np.isfinite(changed).all():raise ValueError('Nonfinite patched score')
        changed[y[:,None]==cols[None,:]]=-np.inf
        i=changed.argmax(axis=1);s=changed[row,i];c=cols[i]
        replace=(s>best)|((s==best)&(c<rival))
        best=np.where(replace,s,best);rival=np.where(replace,c,rival)
    if not np.isfinite(best).all():raise ValueError('No valid competitor')
    return best,rival


def _rounding_guard(x,amax):
    """Conservative FP64 cancellation safeguard, not an interval proof.

    D*max(abs(x))*max(abs(W)) bounds sum(abs(x_j*w_j)).
    Account for both dot products and the subsequent margin comparison.
    """
    d=x.shape[1];eps=np.finfo(np.float64).eps
    if 2*d*eps>=1:raise ValueError('Feature dimension exceeds numerical guard')
    gamma=(2*d*eps)/(1-2*d*eps)
    guard=np.max(np.abs(x),axis=1)*amax*(8*gamma*d)
    if not np.isfinite(guard).all():raise ValueError('Nonfinite numerical comparison guard')
    return guard


def _metrics(target_score,best,rival,required,atol,rtol,rounding_guard):
    gap=target_score-best-required
    tolerance=atol+rtol*np.maximum(1.,np.abs(target_score)+np.abs(best)+np.abs(required))+rounding_guard
    if not np.isfinite(gap).all() or not np.isfinite(tolerance).all():raise ValueError('Nonfinite margin comparison')
    passed=gap>=tolerance
    return {'verified':bool(passed.all()),'rows':len(gap),'passed_rows':int(passed.sum()),
            'worst_margin_slack':float(gap.min()),'target_scores':target_score.tolist(),
            'strongest_foil_columns':rival.tolist(),'strongest_foil_scores':best.tolist(),
            'margins':(target_score-best).tolist(),'margin_slack':gap.tolist(),
            'tolerance':tolerance.tolist(),'roundoff_guard':rounding_guard.tolist(),'row_passed':passed.tolist()}


def verify_full_vocabulary(features,projector,targets,required_margin,*,radius,patch=None,
        mutable_columns=None,protected_basis=None,protected_radius=None,chunk=2048,atol=1e-9,rtol=1e-8):
    """Independent full scan; never trusts the optimization frontier."""
    src,x,y,r,rho,mask,q,eps=_problem(features,projector,targets,required_margin,radius,mutable_columns,protected_basis,protected_radius,chunk)
    atol,rtol=_limit(atol,'atol'),_limit(rtol,'rtol')
    if min(atol,rtol)<1e-12:raise ValueError('Numerical tolerance cannot be below 1e-12')
    cols,values,norm,drift=_patch(src,patch,rho,mask,q,eps)
    s,i,amax=_scan(src,x,y,chunk,cols,values,1,return_amax=True)
    out=_metrics(_target_scores(src,x,y,cols,values),s[:,0],i[:,0],r,atol,rtol,_rounding_guard(x,amax))
    out.update(vocabulary_columns=src.shape[1],touched_columns=len(cols),final_delta_frobenius=norm,
        protected_drift_frobenius=drift,arithmetic='FP64 frozen features on native-dtype values',native_ticks=0,release_permitted=False)
    return out


def active_vocab_intervention(features,projector,targets,required_margin,*,radius,
        mutable_columns=None,protected_basis=None,protected_radius=None,chunk=2048,
        max_rounds=8,max_constraints=512,sweeps=64,outer_steps=8,atol=1e-9,rtol=1e-8):
    """Grow just the violating target/foil pairs; solve from the original source.

    The cache is valid only for the same frozen source/features. A successful
    proposal requires a second independent full scan. Infeasibility claims
    use original margins, never the numerical search buffer.
    """
    src,x,y,r,rho,mask,q,eps=_problem(features,projector,targets,required_margin,radius,mutable_columns,protected_basis,protected_radius,chunk)
    if type(max_rounds) is not int or not 1<=max_rounds<=32 or type(max_constraints) is not int or not 1<=max_constraints<=1024:
        raise ValueError('Invalid active constraint budget')
    atol,rtol=_limit(atol,'atol'),_limit(rtol,'rtol')
    if min(atol,rtol)<1e-12:raise ValueError('Numerical tolerance cannot be below 1e-12')
    if type(sweeps) is not int or not 1<=sweeps<=256 or type(outer_steps) is not int or not 0<=outer_steps<=32:
        raise ValueError('Invalid bounded inner solver budget')
    k=min(src.shape[1]-1,len(x)+max_constraints+1)
    empty=np.empty(0,dtype=np.intp);empty_values=np.empty((src.shape[0],0),dtype=src.dtype)
    top,ids,source_amax=_scan(src,x,y,chunk,empty,empty_values,k,return_amax=True)
    frontier=(top,ids)
    baseline=_metrics(_target_scores(src,x,y,empty,empty_values),frontier[0][:,0],frontier[1][:,0],r,atol,rtol,_rounding_guard(x,source_amax))
    result={'status':'INCONCLUSIVE','candidate':None,'vocabulary_columns':src.shape[1],
        'frontier_size':k,'frontier_bytes':frontier[0].nbytes+frontier[1].nbytes,
        'full_vocabulary_scans':1,'frontier_checks':0,'baseline':baseline,'rounds':[],
        'active_constraints':0,'active_pairs':[],'minimum_delta_lower_bound':0.,'minimum_delta_upper_bound':None,
        'native_ticks':0,'release_permitted':False,'full_registered_vocabulary_verified':False}
    if baseline['verified']:
        result.update(status='ALREADY_SATISFIED',full_registered_vocabulary_verified=True,minimum_delta_upper_bound=0.,
                      stop_reason='baseline_full_scan_passed')
        return result
    active=set();current=baseline
    # Bound the small numerical buffer by the unit-norm score scale. It is a
    # search aid only, never part of a claimed original infeasibility witness.
    buffer=8*(atol+rtol*np.maximum(1.,2*np.linalg.norm(x,axis=1)*(1+_NORM_RTOL+_NORM_ATOL)+r)
              +_rounding_guard(x,max(source_amax,1+_NORM_RTOL+_NORM_ATOL)))
    for step in range(max_rounds):
        adds={(i,int(current['strongest_foil_columns'][i])) for i,ok in enumerate(current['row_passed']) if not ok}-active
        if not adds:
            result['stop_reason']='active_set_or_numerical_stall';break
        if len(active|adds)>max_constraints:
            result['stop_reason']='constraint_budget';break
        active|=adds
        pairs=sorted(active);rows=np.array([p[0] for p in pairs]);foils=np.array([p[1] for p in pairs]);target=y[rows]
        columns=np.unique(np.r_[target,foils]);w=src.take(columns)
        local_y=np.searchsorted(columns,target);local_z=np.searchsorted(columns,foils)
        options=dict(radius=rho,mutable_columns=mask[columns],protected_basis=q,protected_radius=eps,sweeps=sweeps,outer_steps=outer_steps)
        args=(x,w,rows,local_y,local_z)
        original_threshold=r[rows]
        solved=minimal_intervention(*args,original_threshold+buffer[rows],**options)
        first_status=solved['status'];used_original=False
        # Any infeasibility claim about buffered margins is only a heuristic.
        if solved['candidate'] is None and solved['status']!='ALREADY_SATISFIED':
            solved=minimal_intervention(*args,original_threshold,**options);used_original=True
        # Re-evaluate the *original* relaxed lower bound using any available
        # nonnegative dual, even if it came from the buffered search.
        if 'relaxation_dual_coefficients' in solved:
            p,_=_native_problem(*args,original_threshold,rho,mask[columns],q,eps)
            result['minimum_delta_lower_bound']=max(result['minimum_delta_lower_bound'],_lower_bound(p,np.asarray(solved['relaxation_dual_coefficients'])))
        log={'round':step+1,'added_constraints':len(adds),'active_constraints':len(active),
             'selected_columns':len(columns),'buffered_status':first_status,'used_original_fallback':used_original,
             'solver_status':solved['status']}
        result['rounds'].append(log);result['active_constraints']=len(active)
        if used_original and solved['status'] in ('NUMERICAL_BUDGET_INFEASIBLE','NUMERICAL_CONSTRAINT_INFEASIBLE'):
            result.update(status='NUMERICAL_FULL_VOCAB_INFEASIBILITY_WITNESS',stop_reason='original_active_subset_infeasible',
                infeasible_pairs=pairs,subset_certificate=solved);break
        patch=solved['candidate']
        if patch is None:
            result['stop_reason']='no_constructive_subset_proposal';break
        cols=columns[np.asarray(patch['column_indices'])]
        native_patch={'column_indices':cols.tolist(),'values':patch['values'],'dtype':patch['dtype'],'sha256':patch['sha256']}
        touched,values,norm,drift=_patch(src,native_patch,rho,mask,q,eps)
        best,rival=_frontier_scores(src,x,y,frontier,touched,values)
        patched_amax=max(source_amax,float(np.max(np.abs(values)))) if len(touched) else source_amax
        current=_metrics(_target_scores(src,x,y,touched,values),best,rival,r,atol,rtol,_rounding_guard(x,patched_amax))
        result['frontier_checks']+=1
        log.update(frontier_passed_rows=current['passed_rows'],worst_margin_slack=current['worst_margin_slack'],
                   touched_columns=len(touched),final_delta_frobenius=norm)
        if current['verified']:
            audit=verify_full_vocabulary(x,src,y,r,radius=rho,patch=native_patch,mutable_columns=mask,
                protected_basis=q,protected_radius=eps,chunk=chunk,atol=atol,rtol=rtol)
            result['full_vocabulary_scans']+=1;result['final_audit']=audit
            if not audit['verified']:
                result['stop_reason']='independent_full_scan_rejected';break
            if result['minimum_delta_lower_bound']>norm+1e-8*max(1.,norm):
                raise RuntimeError('Relaxation lower bound contradicts verified full-vocabulary patch')
            result.update(status='VERIFIED_FULL_REGISTERED_VOCAB_CANDIDATE',candidate=native_patch,
                full_registered_vocabulary_verified=True,minimum_delta_upper_bound=norm,
                optimality_gap=max(0.,norm-result['minimum_delta_lower_bound']),stop_reason='final_independent_full_scan_passed')
            break
    else:
        result['stop_reason']='round_budget'
    result['active_pairs']=[list(p) for p in sorted(active)]
    return result


def solve_native_full_vocabulary(core,batch,capture_receipt,requests,*,anchor_path,anchor_receipt,
        radius,mutable_columns=None,protected_basis=None,protected_radius=None,chunk=2048,
        max_rounds=8,max_constraints=512,sweeps=64,outer_steps=8,atol=1e-9,rtol=1e-8):
    """Read-only full *registered* vocabulary probe on verified native captures.

    requests: explicit (position_id, positive_raw_margin) pairs. The canonical
    target is from the capture. Missing events suppress constructive output.
    No claims for unregistered tokenizer entries or other correct alternatives.
    """
    from tools.probes.sll_margin_certificate import _native_capture_probe
    return _native_capture_probe(core,batch,capture_receipt,requests,anchor_path=anchor_path,
        anchor_receipt=anchor_receipt,radius=radius,mutable_columns=mutable_columns,
        protected_basis=protected_basis,protected_radius=protected_radius,
        solver=active_vocab_intervention,solver_options=dict(chunk=chunk,max_rounds=max_rounds,
            max_constraints=max_constraints,sweeps=sweeps,outer_steps=outer_steps,atol=atol,rtol=rtol),
        result_key='full_vocabulary_intervention',preserve_dtype=True,full_vocabulary=True)
