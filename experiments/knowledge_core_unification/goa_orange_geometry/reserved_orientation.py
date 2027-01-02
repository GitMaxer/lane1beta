"""GEO05: fixed-budget residual orientation growth with exact old-context gates.

Reserve rank slots before learning. Original frame U never changes; V grows
only into its unused orthogonal complement. Metric is base plus a signed gated
correction for each active V_j. A zero correction is not a zero metric weight:
that direction retains the strictly-positive base residual weight. Local
updates can change only the requested anchor row; contexts with zero share of
that anchor keep exactly the same numerical execution, including old V gates.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .geometry import EffectBatch,assert_independent_batches,_readonly,_finite,_contexts,_ids,_fit_positive,_no_collapse
from .learned_orientation import BasisFit,OrientedMetric,_features,_batch_digest


def _unique(values): return tuple(sorted(set(values)))


def _project_out(d,span):
    return d-(d@span)@span.T


def _direction(fit:EffectBatch,residual,span,method,seed,relative_ridge):
    d=fit.left-fit.right
    d=_project_out(_project_out(d,span),span)
    width=d.shape[1]
    if method=='random':
        candidate=np.random.default_rng(seed).normal(size=width)
    elif method=='effect':
        w=np.sqrt(fit.group_weights())
        kernel=(d@d.T)**2;kernel*=w[:,None];kernel*=w[None,:]
        eigscale=float(np.mean(np.diag(kernel)))
        if eigscale<=1e-25: raise ValueError('no supported residual direction')
        kernel.flat[::len(kernel)+1]+=max(relative_ridge*eigscale,1e-12)
        alpha=np.linalg.solve(kernel,residual*w)*w
        form=d.T@(alpha[:,None]*d);form=(form+form.T)/2
        eig,vec=np.linalg.eigh(form)
        if np.max(np.abs(eig))<=1e-12: raise ValueError('no detected residual effect signal')
        candidate=vec[:,np.argmax(np.abs(eig))]
    else: raise ValueError('unknown growth method')
    v=_project_out(_project_out(candidate,span),span)
    norm=float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm<=1e-10: raise ValueError('residual direction not identifiable')
    v=v/norm
    if v[np.argmax(np.abs(v))]<0:v=-v
    return v


@dataclass(frozen=True,eq=False)
class ReservedOrientation:
    frame: BasisFit
    base_weights: np.ndarray
    reserve_basis: np.ndarray # D x reserve, inactive zero columns
    corrections: np.ndarray # anchor x reserve, inactive zero columns
    active: int
    seen_evidence_ids: tuple[str,...]
    seen_source_groups: tuple[str,...]
    receipts: tuple[tuple[str,...],...]=()
    floor: float=1e-5

    def __post_init__(self):
        u=self.frame.basis; w=_finite(self.base_weights,'base weights'); v=_finite(self.reserve_basis,'residual reserve'); g=_finite(self.corrections,'residual corrections')
        if w.ndim!=2 or len(w)==0 or w.shape[1]!=u.shape[1]+1 or v.ndim!=2 or v.shape[0]!=u.shape[0] or u.shape[1]+v.shape[1]>=u.shape[0] or g.shape!=(len(w),v.shape[1]):
            raise ValueError('incompatible reserved orientation layout')
        if not math.isfinite(self.floor) or self.floor<=0 or np.any(w<self.floor): raise ValueError('positive base metric required')
        if isinstance(self.active,bool) or not isinstance(self.active,int) or not 0<=self.active<=v.shape[1]: raise ValueError('invalid active reserve count')
        if np.any(v[:,self.active:]!=0) or np.any(g[:,self.active:]!=0): raise ValueError('inactive reserve must have zero payload')
        if self.active:
            a=v[:,:self.active]
            if not np.allclose(a.T@a,np.eye(self.active),rtol=0,atol=2e-10) or not np.allclose(u.T@a,0,rtol=0,atol=2e-10):
                raise ValueError('active growth directions must be mutually orthogonal and outside original frame')
            # gamma is a *correction* to residual weight, not a standalone
            # eigenvalue. Keep all actual weights positive even after subtraction
            # and reconstruction rounding.
            if np.any(w[:,-1,None]+g[:,:self.active]<self.floor/2): raise ValueError('residual correction violates metric positivity')
        object.__setattr__(self,'base_weights',_readonly(w));object.__setattr__(self,'reserve_basis',_readonly(v));object.__setattr__(self,'corrections',_readonly(g))
        object.__setattr__(self,'seen_evidence_ids',_ids(self.seen_evidence_ids));object.__setattr__(self,'seen_source_groups',_ids(self.seen_source_groups))
        object.__setattr__(self,'receipts',tuple(tuple(str(x) for x in r) for r in self.receipts))

    @classmethod
    def from_metric(cls,metric:OrientedMetric,fit:EffectBatch,cal:EffectBatch,*,reserve:int):
        assert_independent_batches(fit,cal)
        if fit.source_version!=metric.frame.source_version or cal.source_version!=metric.frame.source_version or metric.frame.evidence_digest!=_batch_digest(fit) or set(metric.evidence_ids)!=set(fit.evidence_ids):
            raise ValueError('reserve creation needs exact initial FIT and source-independent CAL')
        if isinstance(reserve,bool) or not isinstance(reserve,int) or reserve<1: raise ValueError('positive rank reserve required')
        width=metric.frame.basis.shape[0]
        return cls(metric.frame,metric.weights,np.zeros((width,reserve)),np.zeros((len(metric.weights),reserve)),0,_unique(fit.evidence_ids+cal.evidence_ids),_unique(fit.source_groups+cal.source_groups),(('initial',metric.frame.evidence_digest,_batch_digest(cal)),),metric.floor)

    @property
    def capacity(self):return self.reserve_basis.shape[1]

    @property
    def numeric_nbytes(self):
        """Reserved floating payload, including zero unused slots; metadata excluded."""
        return self.frame.basis.nbytes+self.base_weights.nbytes+self.reserve_basis.nbytes+self.corrections.nbytes+8

    def squared_distance(self,left,right,context,*,source_version:str):
        if source_version!=self.frame.source_version: raise ValueError('stale reserved orientation source version')
        c=_contexts(context,len(self.base_weights)); f=_features(left,right,self.frame.basis)
        d2=np.sum(f*(c@self.base_weights),axis=-1)
        # Do not change execution or sum zero columns for unaffected contexts.
        # Sequential slots preserve order of previously active contributions.
        delta=None
        for j in range(self.active):
            coefficient=c@self.corrections[:,j]
            if not np.any(coefficient!=0):continue
            if delta is None:delta=np.asarray(left,dtype=np.float64)-np.asarray(right,dtype=np.float64)
            term=(delta@self.reserve_basis[:,j])**2*coefficient
            d2=np.where(coefficient!=0,d2+term,d2)
        d2=_finite(d2,'reserved orientation distance')
        if np.any(d2<0): raise ValueError('numerical cancellation violated distance positivity')
        return _no_collapse(d2,np.asarray(left,dtype=np.float64),np.asarray(right,dtype=np.float64))

    def _span(self):return np.concatenate((self.frame.basis,self.reserve_basis[:,:self.active]),axis=1)

    def _score(self,batch):
        prediction=self.squared_distance(batch.left,batch.right,batch.context,source_version=batch.source_version)
        return float(np.sqrt(np.average((prediction-batch.effect_squared)**2,weights=batch.group_weights())))

    def _validate_revision(self,anchor,fit,cal):
        if not isinstance(anchor,int) or isinstance(anchor,bool) or not 0<=anchor<len(self.base_weights):raise ValueError('unknown target anchor')
        assert_independent_batches(fit,cal)
        seen=set(self.seen_evidence_ids); groups=set(self.seen_source_groups)
        for b in (fit,cal):
            if b.source_version!=self.frame.source_version:raise ValueError('stale growth source version')
            if seen.intersection(b.evidence_ids) or groups.intersection(b.source_groups):raise ValueError('growth evidence previously consumed or correlated with past source group')
            selector=np.broadcast_to(np.eye(len(self.base_weights))[anchor],b.context.shape)
            if not np.array_equal(b.context,selector):raise ValueError('growth requires pure target anchor observations')
            if len(set(b.source_groups))<2:raise ValueError('independent source support required')

    def _fit_target(self,anchor,fit,direction=None,ridge=.01):
        r=self.frame.basis.shape[1]; active=self.active
        v=self.reserve_basis.copy()
        if direction is not None:
            if active==self.capacity:raise ValueError('residual rank budget saturated')
            v[:,active]=direction;active+=1
        span=np.concatenate((self.frame.basis,v[:,:active]),axis=1)
        f=_features(fit.left,fit.right,span)
        weight=np.sqrt(fit.group_weights());design=f*weight[:,None]
        if np.linalg.matrix_rank(design)<design.shape[1]:raise ValueError('unidentified anchor growth weights')
        prev=self.base_weights[anchor]
        warm=np.concatenate((prev[:r],prev[-1]+self.corrections[anchor,:active],prev[[-1]]))
        fitted=_fit_positive(design,fit.effect_squared*weight,warm,ridge,self.floor)
        base=self.base_weights.copy();base[anchor]=np.concatenate((fitted[:r],fitted[[-1]]))
        gamma=self.corrections.copy();gamma[anchor,:active]=fitted[r:-1]-fitted[-1]
        return ReservedOrientation(self.frame,base,v,gamma,active,self.seen_evidence_ids,self.seen_source_groups,self.receipts,self.floor)

    def grow_anchor(self,anchor:int,fit:EffectBatch,cal:EffectBatch,*,method='effect',seed:int=0,min_relative_gain=.02,ridge=.01,relative_ridge=.05):
        """CAL-gated local growth; rejects reuse and never exceeds reserved rank.

        The fixed-frame weight-only candidate and at most one new direction see
        identical new FIT/CAL observations. The growth candidate must improve
        over both incumbent and fixed candidate. At capacity, only a beneficial
        fixed-weights revision can be accepted; expansion is explicitly refused.
        All consumed FIT/CAL receipts stay recorded, including rejected trials.
        """
        if method not in ('effect','random') or not math.isfinite(min_relative_gain) or not 0<=min_relative_gain<1 or not math.isfinite(relative_ridge) or relative_ridge<=0:raise ValueError('invalid growth settings')
        self._validate_revision(anchor,fit,cal)
        before=self._score(cal); fixed=None; fixed_score=None; grown=None; grown_score=None; failure=None
        try:
            fixed=self._fit_target(anchor,fit,ridge=ridge);fixed_score=fixed._score(cal)
        except (ValueError,RuntimeError) as e:failure=str(e)
        if self.active<self.capacity and fixed is not None:
            try:
                residual=fit.effect_squared-fixed.squared_distance(fit.left,fit.right,fit.context,source_version=fit.source_version)
                direction=_direction(fit,residual,self._span(),method,seed,relative_ridge)
                grown=self._fit_target(anchor,fit,direction=direction,ridge=ridge);grown_score=grown._score(cal)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:failure=str(e)
        if grown_score is not None and grown_score<(1-min_relative_gain)*min(before,fixed_score):
            selected=grown;status='grown';accepted=True
        elif fixed_score is not None and fixed_score<(1-min_relative_gain)*before:
            selected=fixed;status='weight_only_capacity_full' if self.active==self.capacity else 'weight_only';accepted=True
        else:
            selected=self;status='capacity_saturated' if self.active==self.capacity else 'no_qualified_gain';accepted=False
        eids=_unique(self.seen_evidence_ids+fit.evidence_ids+cal.evidence_ids);groups=_unique(self.seen_source_groups+fit.source_groups+cal.source_groups)
        receipt=(str(anchor),method,status,_batch_digest(fit),_batch_digest(cal))
        selected=ReservedOrientation(selected.frame,selected.base_weights,selected.reserve_basis,selected.corrections,selected.active,eids,groups,self.receipts+(receipt,),selected.floor)
        return GrowthDecision(selected,status,accepted,before,fixed_score,grown_score,failure)


@dataclass(frozen=True,eq=False)
class GrowthDecision:
    model: ReservedOrientation
    status: str
    accepted: bool
    incumbent_cal_rmse: float
    fixed_cal_rmse: float|None
    grown_cal_rmse: float|None
    candidate_failure: str|None
