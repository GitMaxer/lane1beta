"""Calibrated numerical agreement of two observed source views.

Same target overlap, correlated views never independent evidence votes.
Compact separate intercepts retain both single predictions for discrepancy
and missing-view fallback (one extra rank-vector vs baked equal fusion).
Exact identity mismatch rejected before numeric geometry. CAL-selective
scores are uncertainty diagnostics, not truth/identity authentication.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from hashlib import sha256
from fractions import Fraction
import numpy as np
from .multichart_acquisition import MultiChartMap
from .benchmark_wisdm_interspace import weights

SCORES=('discrepancy','source_norm','prediction_norm','random')

@dataclass(frozen=True)
class SourceObservation:
    identity:str
    coordinate:tuple[float,...]

@dataclass(frozen=True)
class AgreementOperator:
    source_widths:tuple[int,int]
    source_mean:np.ndarray
    source_scale:np.ndarray
    matrix:np.ndarray
    intercepts:np.ndarray
    target_mean:np.ndarray
    target_scale:np.ndarray
    basis:np.ndarray
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        if len(self.source_widths)!=2 or any(type(w)is not int or w<1 for w in self.source_widths):raise ValueError('explicit two chart widths')
        for k in ('source_mean','source_scale','matrix','intercepts','target_mean','target_scale','basis'):
            a=np.asarray(getattr(self,k),dtype='<f8')
            if not np.isfinite(a).all():raise ValueError('finite exact agreement model')
            object.__setattr__(self,k,np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape))
        d=sum(self.source_widths);r,t=self.basis.shape
        if self.source_mean.shape!=(d,)or self.source_scale.shape!=(d,)or self.matrix.shape!=(d,r)or self.intercepts.shape!=(2,r)or self.target_mean.shape!=(t,)or self.target_scale.shape!=(t,)or np.any(self.source_scale<=0)or np.any(self.target_scale<=0)or not np.allclose(self.basis@self.basis.T,np.eye(r),atol=2e-10,rtol=0):raise ValueError('exact source/target overlap shapes')

    @property
    def rank(self):return self.basis.shape[0]
    @property
    def unknown_rank(self):return self.basis.shape[1]-self.rank
    @property
    def map_bytes(self):return sum(getattr(self,k).nbytes for k in ('source_mean','source_scale','matrix','intercepts','target_mean','target_scale','basis'))
    def standardized(self,x,view):
        if view not in (0,1):raise ValueError('explicit source view')
        x=np.asarray(x,float);i=sum(self.source_widths[:view]);j=i+self.source_widths[view]
        if x.ndim not in (1,2)or x.shape[-1]!=self.source_widths[view]or not np.isfinite(x).all():raise ValueError('observed source shape')
        return (x-self.source_mean[i:j])/self.source_scale[i:j]
    def single(self,x,view):
        z=self.standardized(x,view);i=sum(self.source_widths[:view]);j=i+self.source_widths[view]
        return z@self.matrix[i:j]+self.intercepts[view]
    def pair(self,A,B):
        a=self.single(A,0);b=self.single(B,1)
        if a.shape!=b.shape:raise ValueError('matched source observations')
        return a,b,.5*(a+b)
    def target_overlap(self,Y):return ((np.asarray(Y)-self.target_mean)/self.target_scale)@self.basis.T
    def diagnostic(self,z):return (np.asarray(z)@self.basis)*self.target_scale+self.target_mean


def compact_agreement(a,b):
    if type(a)is not MultiChartMap or type(b)is not MultiChartMap or a.input_charts!=(0,)or b.input_charts!=(1,)or a.rank!=b.rank:
        raise ValueError('explicit separately fitted source maps')
    for k in ('target_mean','target_scale','basis'):
        if getattr(a,k).shape!=getattr(b,k).shape or getattr(a,k).tobytes()!=getattr(b,k).tobytes():raise ValueError('exact common target overlap')
    return AgreementOperator((a.input_widths[0],b.input_widths[0]),np.r_[a.source_mean,b.source_mean],np.r_[a.source_scale,b.source_scale],
        np.vstack((a.matrix,b.matrix)),np.vstack((a.translation,b.translation)),a.target_mean,a.target_scale,a.basis)


def score_arrays(op,A,B,identities,seed=0):
    a,b,_=op.pair(A,B);za=op.standardized(A,0);zb=op.standardized(B,1)
    if a.ndim!=2 or len(identities)!=len(a)or len(set(identities))!=len(a):raise ValueError('exact distinct observed identities')
    random=np.asarray([int.from_bytes(sha256(f'{seed}:{k}'.encode()).digest()[:8],'big')/2**64 for k in identities])
    return dict(discrepancy=np.mean((a-b)**2,axis=1),source_norm=np.maximum(np.mean(za**2,axis=1),np.mean(zb**2,axis=1)),
                prediction_norm=np.maximum(np.mean(a**2,axis=1),np.mean(b**2,axis=1)),random=random)

@dataclass(frozen=True)
class AgreementGate:
    score_name:str
    target_coverage:float
    threshold:float
    cal_coverage:float
    cal_gain:float
    cal_groups:int
    active:bool
    execution_permitted:bool=field(default=False,init=False)


def calibrate_gate(score,errors,g,*,name='discrepancy',coverage=.5,min_gain=.05):
    score,errors,g=np.asarray(score,float),np.asarray(errors,float),np.asarray(g)
    if (name not in SCORES or score.ndim!=1 or errors.shape!=score.shape or g.shape!=score.shape or len(set(g))<2
        or not np.isfinite(score).all()or not np.isfinite(errors).all()or np.any(errors<0)or not 0<coverage<1 or not 0<=min_gain<1):raise ValueError('independent CAL evidence')
    w=weights(g);order=np.argsort(score,kind='stable');unique,gi,counts=np.unique(g,return_inverse=True,return_counts=True)
    # Exact rational actor weights prevent a floating .4999999 boundary
    # from admitting an extra whole tied-score group.
    cum=Fraction(0);goal=Fraction(str(coverage));threshold=float(score[order[-1]])
    for i in order:
        cum+=Fraction(1,len(unique)*int(counts[gi[i]]))
        if cum>=goal:threshold=float(score[i]);break
    accept=score<=threshold;kept_groups=len(set(g[accept]));served=float(w@accept.astype(float))
    base=float(w@errors);cond=float(weights(g[accept])@errors[accept])if accept.any()else float('inf');gain=1-cond/max(base,1e-12)
    # Fixed quantile, not a CAL-tuned threshold grid; activate only measured
    # benefit at independently represented groups. No statistical guarantee.
    return AgreementGate(name,coverage,threshold,served,gain,kept_groups,bool(kept_groups==len(set(g)) and gain>=min_gain))

@dataclass(frozen=True)
class AgreementReading:
    status:str
    overlap:tuple[float,...]=()
    unknown_target_rank:int=0
    source_views:tuple[int,...]=()
    discrepancy:float|None=None
    execution_permitted:bool=field(default=False,init=False)


def read_agreement(op,gate,A:SourceObservation|None,B:SourceObservation|None,*,single_qualified=(False,False),seed=0):
    if type(op)is not AgreementOperator or type(gate)is not AgreementGate or type(single_qualified)is not tuple or len(single_qualified)!=2 or any(type(v)is not bool for v in single_qualified):return AgreementReading('invalid_operator')
    if gate.score_name not in SCORES or not np.isfinite(gate.threshold):return AgreementReading('invalid_gate')
    if A is not None and type(A)is not SourceObservation or B is not None and type(B)is not SourceObservation:return AgreementReading('invalid_source_observation')
    if any(v is not None and (type(v.identity)is not str or not v.identity)for v in (A,B)):return AgreementReading('invalid_source_identity')
    if A is None and B is None:return AgreementReading('both_views_missing')
    if A is not None and B is not None and A.identity!=B.identity:return AgreementReading('identity_mismatch')
    if A is None or B is None:
        i=1 if A is None else 0;obs=B if A is None else A
        if not single_qualified[i]:return AgreementReading('missing_view_unqualified_single')
        try:z=op.single(obs.coordinate,i)
        except ValueError:return AgreementReading('source_not_observed')
        return AgreementReading('single_source_candidate',tuple(map(float,z)),op.unknown_rank,(i,))
    if not all(single_qualified):return AgreementReading('agreement_unqualified_source_map')
    if not gate.active:return AgreementReading('gate_not_calibrated')
    try:
        values=score_arrays(op,np.asarray([A.coordinate]),np.asarray([B.coordinate]),(A.identity,),seed=seed);a,b,z=op.pair(A.coordinate,B.coordinate)
    except ValueError:return AgreementReading('source_not_observed')
    disc=float(values['discrepancy'][0]);score=float(values[gate.score_name][0])
    if score>gate.threshold:return AgreementReading('numerical_discrepancy_refused',discrepancy=disc)
    return AgreementReading('agreement_candidate_only',tuple(map(float,z)),op.unknown_rank,(0,1),disc)
