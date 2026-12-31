"""Append-only acquisition into fixed source-qualified topology with CAL retention.

New independent source rows update M counts without changing Θ. Previously
admitted queries must retain their exact authoritative current source pins;
separate old/new CAL panels guard drift rather than average a failure away.
Predictions remain inferred, no native or factual write API.
"""
import math
import numpy as np
from ..hkb.contract import require
from ..blue_wave17_hypergraph.hypergraph import _observations_on_body,_validate_disjoint,_cohort,_counts
from ..blue_wave17_junction.junction import Factor,Model,_factors,_logprob,_seal
from .compact import Compact,_known,_qhash,_pin,_pack
from .tracker import _source
from .oneview import _view

class QualificationError(ValueError):
    def __init__(self,message,receipt):
        super().__init__(message);self.receipt=receipt

def append(owner,prior,fq,cq,new_fq,new_cq,*,old_nll_budget=.05):
    require(type(prior)is Compact and _known(prior),'issued previous compact state')
    require(type(fq)is tuple and type(cq)is tuple and _qhash(fq)==prior.fit_queries_sha and _qhash(cq)==prior.cal_queries_sha,'old cohort inventory mismatch')
    require(type(new_fq)is tuple and type(new_cq)is tuple and len(new_fq)>=24 and len(new_cq)>=24,'minimum independent new FIT/CAL')
    require(type(old_nll_budget)in (float,int)and math.isfinite(old_nll_budget)and 0<=old_nll_budget<=.1,'declared retention budget')
    generation,scope,body=_view(owner);d=prior.model.facets
    # This qualification deliberately reconstructs old source rows too. It is
    # not called a cheap incremental journal refresh, only exact frozen M delta.
    oldf=_observations_on_body(body,scope,fq,d,'fit');oldc=_observations_on_body(body,scope,cq,d,'validate')
    require(tuple(_pin(r.pins)for r in oldf)==prior.fit_pins and tuple(_pin(r.pins)for r in oldc)==prior.cal_pins,'old source revision or conflict; use refresh first')
    newf=_observations_on_body(body,scope,new_fq,d,'fit');newc=_observations_on_body(body,scope,new_cq,d,'validate')
    fr=oldf+newf;cr=oldc+newc;_validate_disjoint(fr,cr)
    require(len({r.entity for r in fr})==len(fr) and len({g for r in fr for g in r.groups})==sum(len(r.groups)for r in fr),'FIT source reuse')
    require(len({r.entity for r in cr})==len(cr) and len({g for r in cr for g in r.groups})==sum(len(r.groups)for r in cr),'CAL source reuse')
    require(all(r.location==prior.model.location for r in (*fr,*cr)),'source scope/context/role drift')
    nx=np.array([r.labels for r in newf]);x=np.array([r.labels for r in fr]);oldy=np.array([r.labels for r in oldc]);newy=np.array([r.labels for r in newc]);factors=[]
    for f in prior.model.factors:
        count=np.asarray(f.counts,dtype=np.int64)+_counts(nx,f.axes);require(int(count.sum())==len(fr),'invalid added source counts');factors.append(Factor(f.axes,f.separator,tuple(map(int,count))))
    rebuilt=_factors(x,tuple((f.axes,f.separator)for f in prior.model.factors));require(tuple(factors)==rebuilt,'count exactness against rebuild')
    oldloss=_logprob(prior.model.factors,oldy,prior.model.alpha)-_logprob(factors,oldy,prior.model.alpha);old_upper=float(oldloss.mean()+1.96*oldloss.std(ddof=1)/math.sqrt(len(oldy)))
    independent=_factors(x,tuple(((i,),())for i in range(len(d))));newgain=_logprob(factors,newy,prior.model.alpha)-_logprob(independent,newy,prior.model.alpha);new_lower=float(newgain.mean()-1.96*newgain.std(ddof=1)/math.sqrt(len(newy)))
    receipt=dict(old_nll_delta=float(oldloss.mean()),old_upper=old_upper,new_gain=float(newgain.mean()),new_lower=new_lower,old_nll_budget=old_nll_budget,added_fit=len(newf),added_cal=len(newc),same_theta=True,counts_rebuild_exact=True)
    if old_upper>old_nll_budget:raise QualificationError('old CAL retention refused',receipt)
    if prior.model.method!='independent' and new_lower<=0:raise QualificationError('new CAL qualification refused',receipt)
    m=Model(generation,d,prior.model.location,tuple(factors),_source(fr,cr),_cohort(fr,cr),prior.model.alpha,len(fr),len(cr),prior.model.method);require(m.theta==prior.model.theta and owner.digest()==generation,'theta/owner drift');m=_seal(m)
    return _pack(m,fq+new_fq,cq+new_cq,fr,cr),receipt
