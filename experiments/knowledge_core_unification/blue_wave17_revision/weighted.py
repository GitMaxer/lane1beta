"""Protective predictive adaptation for new source cohorts.

Every observation remains in exact ExperienceCore M; only the derived
conditional probability law uses fractional *predictive* cohort weight.
No weighted votes are advertised as facts. Choose a discrete weight using
source-disjoint CAL-tune and qualify once on independent CAL-guard; require
better new predictive log score than old law and old retention. Refuse rather
than inventing a latent context when unseen shift cannot be disambiguated.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
import numpy as np
from ..hkb.contract import require
from ..blue_wave17_hypergraph.hypergraph import _observations_on_body,_validate_disjoint,_cohort,_counts
from ..blue_wave17_junction.junction import Factor,Model,_logprob,_seal
from .compact import Compact,_known,_qhash,_pin
from .tracker import _source
from .oneview import _view
from .extend import QualificationError

WEIGHTS=(1,2,4,6,8)
@dataclass(frozen=True)
class Weighted:
    predictive:Model
    count_scale:int
    new_weight:int
    old_rows:int
    new_rows:int
    execution_permitted:bool=False

def _half(rows):
    ordered=sorted(rows,key=lambda r:sha256(r.entity.encode()).hexdigest());cut=len(ordered)//2
    require(cut>=24 and len(ordered)-cut>=24,'at least 48 independent calibration sources for tune+guard')
    return tuple(ordered[:cut]),tuple(ordered[cut:])

def _bound(d,sign=1):return float(d.mean()+sign*1.96*d.std(ddof=1)/math.sqrt(len(d)))

def append(owner,prior,fq,cq,new_fq,new_cq,*,old_nll_budget=.05):
    require(type(prior)is Compact and _known(prior),'issued previous compact state')
    require(type(fq)is tuple and type(cq)is tuple and _qhash(fq)==prior.fit_queries_sha and _qhash(cq)==prior.cal_queries_sha,'inventory mismatch')
    require(type(old_nll_budget)in (float,int)and math.isfinite(old_nll_budget)and 0<=old_nll_budget<=.1,'retention budget')
    generation,scope,body=_view(owner);d=prior.model.facets
    oldf=_observations_on_body(body,scope,fq,d,'fit');oldc=_observations_on_body(body,scope,cq,d,'validate')
    require(tuple(_pin(r.pins)for r in oldf)==prior.fit_pins and tuple(_pin(r.pins)for r in oldc)==prior.cal_pins,'old source revision or conflict')
    newf=_observations_on_body(body,scope,new_fq,d,'fit');newc=_observations_on_body(body,scope,new_cq,d,'validate');require(len(newf)>=24,'new source minimum');fr=oldf+newf;cr=oldc+newc;_validate_disjoint(fr,cr)
    for z in (fr,cr):require(len({r.entity for r in z})==len(z)and len({g for r in z for g in r.groups})==sum(len(r.groups)for r in z),'source reuse')
    require(all(r.location==prior.model.location for r in (*fr,*cr)),'source scope drift')
    ot,og=_half(oldc);nt,ng=_half(newc);y=lambda r:np.array([p.labels for p in r]);nx=y(newf)
    old=prior.model.factors;alpha=prior.model.alpha
    def estimate(k):
        fs=[]
        for f in old:
            counts=8*np.asarray(f.counts,dtype=np.int64)+k*_counts(nx,f.axes);require(int(counts.sum())==8*len(oldf)+k*len(newf),'predictive weights exact');fs.append(Factor(f.axes,f.separator,tuple(map(int,counts))))
        return tuple(fs)
    def score(factors,oa,na):
        a=y(oa);b=y(na);loss=_logprob(old,a,alpha)-_logprob(factors,a,alpha*8);gain=_logprob(factors,b,alpha*8)-_logprob(old,b,alpha);return dict(old_mean=float(loss.mean()),old_upper=_bound(loss),new_mean=float(gain.mean()),new_lower=_bound(gain,-1))
    scores={};selected=None
    for k in WEIGHTS:
        f=estimate(k);s=score(f,ot,nt);scores[str(k)]=s
        if s['old_upper']<=old_nll_budget and s['new_mean']>0:selected=k
    receipt=dict(tune=scores,selected=selected,guard=None,counts_are_predictive_only=True)
    if selected is None:raise QualificationError('tune refused all nonzero weights',receipt)
    factors=estimate(selected);guard=score(factors,og,ng);receipt['guard']=guard
    if guard['old_upper']>old_nll_budget or guard['new_lower']<=0:raise QualificationError('independent guard refused selected weight',receipt)
    m=Model(generation,d,prior.model.location,factors,_source(fr,cr),_cohort(fr,cr),float(alpha*8),len(fr),len(cr),'weighted_predictive_only');require(m.theta==prior.model.theta and owner.digest()==generation,'theta/owner drift');m=_seal(m)
    return Weighted(m,8,selected,len(oldf),len(newf)),receipt
