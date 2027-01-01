"""Non-authoritative, feature-selective deep law and exact fact/exception lane."""
from dataclasses import dataclass,field,replace
from hashlib import sha256
import numpy as np
from ..hkb.contract import Observation,encode,require
from ..hkb.body import _id
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .histories import FEATURES,SCHEMA,qualify,field as fact_field,coordinates,same
from .models import SHAPE,FAMILIES,BYTE_CAP,WORK_CAP,CAL_MAE,CAL_MAX,select

@dataclass(frozen=True,slots=True)
class _Admission:
    owner_token:object
    atlas:object
    epoch:int
    feature:int
    spec:object
    proof:str
    digest:str

@dataclass(frozen=True,slots=True)
class Law:
    owner:object
    atlas:object
    epoch:int
    feature:int
    groups:tuple
    support:tuple
    spec:object
    proof:str
    cal_mae:float
    cal_max:float
    fit_count:int
    cal_count:int
    digest:str
    _admission:object=None
    def packed(self):
        return encode(["hkb.deep.law.v1",self.owner._owner.namespace,self.epoch,self.feature,self.groups,self.support,
                       self.proof,self.cal_mae,self.cal_max,self.fit_count,self.cal_count])+self.spec.packed()
    def current(self):
        try:
            self.atlas._check(self.owner._owner)
            cert=self._admission
            return (type(cert)is _Admission and cert.owner_token is self.owner._owner and cert.atlas is self.atlas
                    and cert.epoch==self.epoch==self.atlas.epoch and cert.feature==self.feature and cert.spec is self.spec
                    and cert.proof==self.proof and cert.digest==self.digest and self.owner._atlas is self.atlas
                    and self.cal_mae<=CAL_MAE and self.cal_max<=CAL_MAX and sha256(self.packed()).hexdigest()==self.digest)
        except (ValueError,TypeError,AttributeError):return False
@dataclass(frozen=True,slots=True)
class Tentative:
    # Fit initialization only. No current()/predict()/source authority.
    feature:int
    epoch:int
    proof:str
    spec:object

def train(owner,data,proof,metrics,seed,previous=None,trace=False):
    import tracemalloc
    laws={};reports={};tentative={};previous=previous or {};seen=set();common=heap(owner,seen)
    for feature,parts in data.items():
        fit_x,fit_y=parts["fit"];cal_x,cal_y=parts["validate"]
        for family in FAMILIES:
            key=(feature,family)
            if len(fit_x)<64 or len(cal_x)<32:
                reports[key]=dict(family=family,admitted=False,status="insufficient_qualified_feature",fit_count=len(fit_x),cal_count=len(cal_x))
                continue
            warm=previous.get(key)
            if trace:tracemalloc.start()
            spec,metric=select(family,fit_x,fit_y,cal_x,cal_y,seed+feature, warm=warm.spec if warm else None)
            if trace:
                metric["trace_peak"]=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
            if spec is not None:
                candidate=Tentative(feature,metrics["epoch"],proof,spec)
                candidate_bytes=heap(candidate)
                if candidate_bytes<=BYTE_CAP:tentative[key]=candidate
                metric["tentative_heap"]=candidate_bytes
            metric.update(fit_count=len(fit_x),cal_count=len(cal_x))
            if spec is not None and metric["admitted"]:
                support=tuple(tuple(map(int,np.unique(fit_x[:,i])))for i in range(len(SHAPE)))
                law=Law(owner,owner._atlas,metrics["epoch"],feature,metrics["groups"],support,spec,proof,
                        metric["cal_mae"],metric["cal_max"],len(fit_x),len(cal_x),"")
                digest=sha256(law.packed()).hexdigest()
                law=replace(law,digest=digest,_admission=_Admission(owner._owner,owner._atlas,law.epoch,feature,spec,proof,digest))
                # Actual extra Python model heap includes provenance and byte
                # blobs; common authority/owner is already in the seen set.
                actual=heap(law,seen.copy());wire=len(law.packed())+64
                metric.update(model_heap=actual,model_wire=wire,proof=proof,digest=law.digest)
                if actual<=BYTE_CAP and wire<=BYTE_CAP and law.current():laws[key]=law
                else:metric.update(admitted=False,status="model_capacity_or_stale")
            reports[key]=metric
    chosen={}
    for f in FEATURES:
        candidates=[(reports[k]["model_heap"],reports[k]["cal_mae"],k[1],v)for k,v in laws.items()if k[0]==f]
        if candidates:chosen[f]=min(candidates,key=lambda x:x[:3])[3]
    return laws,reports,chosen,common,tentative

@dataclass(frozen=True,slots=True)
class HistoryIndex:
    owner:object
    atlas:object
    epoch:int
    targets:frozenset
    overflow:bool
    capacity:int
    @classmethod
    def issue(cls,owner,capacity=128):
        require(type(capacity)is int and 1<=capacity<=4096,"bounded exception address capacity")
        keys=set();overflow=False
        for op,raw in owner._journal:
            if op!="write":continue
            r=Observation.parse(raw,owner.parameters)
            if not r.predicate.startswith("act-"):continue
            a,b=owner.roles[r.predicate];key=(r.scope,r.context,r.time,r.predicate,a,r.left,b)
            if key not in keys:
                if len(keys)>=capacity:overflow=True;continue
                keys.add(key)
        return cls(owner,owner._atlas,owner._atlas.epoch,frozenset(keys),overflow,capacity)
    def current(self):
        return self.owner._atlas is self.atlas and self.atlas.epoch==self.epoch
@dataclass(frozen=True,slots=True)
class Result:
    status:str
    feature:int
    weights:tuple|None=None
    level:int|None=None
    source_pins:tuple=()
    model_proof:str|None=None
    cal_residual:float|None=None
    alpha:float|None=None
    execution_permitted:bool=field(default=False,init=False)

def route(owner,key):
    f=factual(owner,_probe(key))
    if f.evidence.status!="observed" or not f.evidence.pins or f.conflict_mask or f.insufficient_mask:return None
    ids={_id(owner._active[sid][1].scope,owner._active[sid][1].event)for sid,*_ in f.evidence.pins}
    if len(ids)!=1:return None
    try:return qualify(owner,next(iter(ids)))
    except ValueError:return None

def recover(memory,key):
    if not memory.current() or not memory.content_current():return None
    expected=factual(memory.owner,_probe(key))
    if expected.evidence.status!="observed" or expected.conflict_mask or expected.insufficient_mask:return None
    _status,received=memory.recover(key)
    if received is None:return None
    actual={i:(level,tuple(p))for i,level,p in received.rows}
    if not same(actual,fact_field(expected)):return None
    return actual,tuple(sorted(expected.evidence.pins))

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
    if type(law)is not Law or law.feature!=feature:return stop("no_qualified_law")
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
