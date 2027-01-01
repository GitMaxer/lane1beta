"""Per-feature source-compatible law capability, distinct from fact authority.

Feature semantic root governs training sufficiency; provenance root binds
current exact receipt set. Unrelated feature versions can survive a source
epoch. Semantic-equivalent receipt changes require new admission with same
immutable Spec, never automatic resurrection of a stale capability.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_deep_law_jan01.histories import FEATURES,SCHEMA,coordinates,same
from ..purple_hkb_deep_law_jan01.models import FAMILIES,BYTE_CAP,CAL_MAE,CAL_MAX,select
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route,recover,Tentative
from ..purple_hkb_compact_issuance_jan01.accounting import heap

@dataclass(frozen=True,slots=True)
class Admission:
    tape:object
    owner:object
    feature:int
    semantic:bytes
    provenance:bytes
    version:int
    spec:object
    digest:str
@dataclass(frozen=True,slots=True)
class TapeLaw:
    tape:object
    feature:int
    semantic:bytes
    provenance:bytes
    version:int
    groups:tuple
    support:tuple
    spec:object
    cal_mae:float
    cal_max:float
    fit_count:int
    cal_count:int
    digest:str
    admission:object=None
    @property
    def proof(self):return self.provenance.hex()
    def packed(self):
        return encode(["hkb.fast-deep-law.v1",self.tape.owner._owner.namespace,self.feature,self.semantic.hex(),self.provenance.hex(),self.version,
                       self.groups,self.support,self.cal_mae,self.cal_max,self.fit_count,self.cal_count])+self.spec.packed()
    def intact(self):
        c=self.admission
        return (type(c)is Admission and c.tape is self.tape and c.owner is self.tape.owner._owner and c.feature==self.feature
                and c.semantic==self.semantic and c.provenance==self.provenance and c.version==self.version and c.spec is self.spec
                and c.digest==self.digest and self.cal_mae<=CAL_MAE and self.cal_max<=CAL_MAX
                and sha256(self.packed()).hexdigest()==self.digest)
    def current(self):
        try:return self.intact() and self.tape.current() and self.tape.roots_for(self.feature)==(self.semantic,self.provenance,self.version)
        except (ValueError,TypeError,AttributeError):return False

def admit(tape,feature,spec,mae,worst,fit_count,cal_count,groups,support):
    require(tape.current() and mae<=CAL_MAE and worst<=CAL_MAX,"qualified current law admission")
    semantic,provenance,version=tape.roots_for(feature)
    l=TapeLaw(tape,feature,semantic,provenance,version,groups,support,spec,mae,worst,fit_count,cal_count,"")
    d=sha256(l.packed()).hexdigest()
    result=replace(l,digest=d,admission=Admission(tape,tape.owner._owner,feature,semantic,provenance,version,spec,d))
    # Tape/authority is common and counted separately; skip its object
    # graph for this conservative per-law cap rather than scanning it.
    seen={id(tape)}
    require(heap(result,seen)<=BYTE_CAP and len(result.packed())+64<=BYTE_CAP,"bounded law metadata")
    return result

def rebind(law):
    """No refit only when exact feature sufficient-statistic root unchanged.

    Old provenance/feature version remains stale after revision or ABA;
    explicit new admission binds current source proof. If roots/version
    never changed, return the exact old capability object.
    """
    require(type(law)is TapeLaw and law.intact() and law.tape.current(),"stale/forged rebind request")
    if law.current():return law
    semantic,_,_=law.tape.roots_for(law.feature)
    require(semantic==law.semantic,"changed feature samples must refit")
    data,groups=law.tape.arrays(law.feature);fit,cal=data["fit"],data["validate"]
    support=tuple(tuple(map(int,np.unique(fit[0][:,i])))for i in range(len(fit[0][0])))
    require(len(fit[0])==law.fit_count and len(cal[0])==law.cal_count and support==law.support,"changed feature split/support")
    return admit(law.tape,law.feature,law.spec,law.cal_mae,law.cal_max,law.fit_count,law.cal_count,groups,support)

def train(tape,seed,features=FEATURES,previous=None):
    laws={};reports={};tentative={};previous=previous or {};seen=set();common=heap(tape,seen)
    for feature in features:
        data,groups=tape.arrays(feature);fit_x,fit_y=data["fit"];cal_x,cal_y=data["validate"]
        for family in FAMILIES:
            k=(feature,family)
            if len(fit_x)<64 or len(cal_x)<32:
                reports[k]=dict(family=family,admitted=False,status="insufficient_qualified_feature",fit_count=len(fit_x),cal_count=len(cal_x));continue
            warm=previous.get(k);spec,metric=select(family,fit_x,fit_y,cal_x,cal_y,seed+feature,warm=warm.spec if warm else None)
            metric.update(fit_count=len(fit_x),cal_count=len(cal_x))
            if spec is not None:
                candidate=Tentative(feature,tape.versions[FEATURES.index(feature)],tape.roots_for(feature)[1].hex(),spec)
                if heap(candidate)<=BYTE_CAP:tentative[k]=candidate
            if spec is not None and metric["admitted"]:
                support=tuple(tuple(map(int,np.unique(fit_x[:,i])))for i in range(fit_x.shape[1]))
                try:
                    law=admit(tape,feature,spec,metric["cal_mae"],metric["cal_max"],len(fit_x),len(cal_x),groups,support)
                    laws[k]=law;metric.update(model_heap=heap(law,seen.copy()),model_wire=len(law.packed())+64,proof=law.proof,digest=law.digest)
                except ValueError:metric.update(admitted=False,status="model_capacity")
            reports[k]=metric
    chosen={}
    for f in features:
        candidates=[(reports[k]["model_heap"],reports[k]["cal_mae"],k[1],v)for k,v in laws.items()if k[0]==f]
        if candidates:chosen[f]=min(candidates,key=lambda x:x[:3])[3]
    return laws,reports,chosen,tentative,common

def predict(memory,req,feature,law,history):
    owner=memory.owner
    def stop(status):return Result(status,feature)
    if not memory.current() or not memory.content_current():return stop("stale_memory")
    if len(req.target)!=7 or req.target[3] not in SCHEMA or SCHEMA[req.target[3]]!=(req.target[4],req.target[6]):
        return stop("unknown_role_or_relation")
    # Exact current acquired target always wins; no model required.
    exact=recover(memory,req.target)
    if exact is not None and feature in exact[0]:
        level,p=exact[0][feature]
        return Result("observed_fact",feature,p,level,exact[1])
    if not history.current() or history.owner is not owner:return stop("stale_exception_index")
    if req.target in history.targets or history.overflow:return stop("revoked_disputed_or_unknown_exception")
    # No law may fill an already-present but unqualified actual target.
    current=factual(owner,_probe(req.target))
    if current.evidence.status not in ("unknown","ungrounded") and current.evidence.pins:
        return stop("target_not_qualified")
    if type(law)is not TapeLaw or law.feature!=feature:return stop("no_qualified_law")
    if not law.current():return stop("stale_law")
    first=route(owner,req.first);second=route(owner,req.second)
    if first is None or second is None or not same(first.after,second.before):return stop("unqualified_prefix")
    if set(first.groups+second.groups).intersection(law.groups):return stop("source_group_overlap")
    try:cell=coordinates(first.row,second.row,req.target,owner.roles)
    except ValueError:return stop("unknown_chain")
    if any(v not in support for v,support in zip(cell,law.support)):return stop("outside_fit_support")
    # The computational input is the actual recovered M, never an expected
    # source value substituted after interference or missing geometry.
    recovered=recover(memory,req.second)
    if recovered is None or feature not in recovered[0]:return stop("unrecoverable_prefix")
    alpha=float(law.spec.predict(np.array([cell]))[0])
    if not np.isfinite(alpha) or not 0<=alpha<=1:return stop("law_outside_domain")
    p=np.asarray(recovered[0][feature][1])
    q=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
    return Result("hypothesis",feature,q,None,tuple(sorted(first.pins+second.pins)),law.proof,law.cal_max,alpha)
