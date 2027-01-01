"""Compact target qualification. A source prior is only an operator proposal.
No source fact import; target fit/cal and disjoint guard source are mandatory.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from struct import Struct,pack,unpack_from
from time import perf_counter
import math
import numpy as np
from ..hkb.contract import require,encode
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,coordinates,same
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route,recover
from ..purple_hkb_deep_law_jan01.models import SHAPE,select,CAL_MAE,CAL_MAX,BYTE_CAP,WORK_CAP
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,D,slots,slot
from ..purple_hkb_patch_bank_jan01.bank import heap
from .prior import Operator,WarmFull,Prior,source_data,local_spec
EPS=1e-6;DELTA=.10
WIRE=Struct("<BHHHddd32s") # active, fit/cal/guard n, fit max, cal max, guard q, exact guard proof
PIN=72
def pin(t):
    s,p,v=t.roots_for(8);return s+p+pack("<Q",v)
def prior_of(model):return model.prior if type(model)in (Operator,WarmFull)else None
@dataclass(frozen=True,slots=True)
class Admission:
    model:object
    target:object
    guard:object
    pins:bytes
    table:bytes
    digest:bytes
@dataclass(frozen=True,slots=True)
class Capability:
    model:object
    target:object
    guard:object
    pins:bytes
    table:bytes
    digest:bytes
    admission:object=None
    def packed(self):
        return encode(["target-qualified-prior.v1",self.target.owner._owner.namespace,self.guard.owner._owner.namespace])+self.pins+self.table+self.model.packed()
    def intact(self):
        a=self.admission
        return type(a)is Admission and a.model is self.model and a.target is self.target and a.guard is self.guard and a.pins is self.pins and a.table is self.table and a.digest is self.digest and sha256(self.packed()).digest()==self.digest
    def current(self):
        try:
            p=prior_of(self.model)
            return bool(self.intact()and self.target.current()and self.guard.current()and pin(self.target)+pin(self.guard)==self.pins and (p is None or p.current()))
        except (ValueError,TypeError,AttributeError):return False
    def active(self,i):return bool(WIRE.unpack_from(self.table,i*WIRE.size)[0])
    def allowed(self,c):return self.current()and self.active(slot(c))
def source_seen(model,target,guard):
    p=prior_of(model);return {id(target),id(guard)}|({id(t)for t in p.tapes}if p is not None else set())
def disjoint(tapes):
    owners=set();ents=set();groups=set()
    for t in tapes:
        require(t.current(),"stale source authority")
        e=set(t._entities);g=set(t._groups)
        require(id(t.owner)not in owners and not ents&e and not groups&g,"independent source/target entity or group overlap")
        owners.add(id(t.owner));ents|=e;groups|=g
def qualify(model,target,guard):
    """No held arguments. Guard cannot substitute for actual target fit."""
    require(model is not None and target is not None and guard is not None,"target fit/cal/independent guard required")
    p=prior_of(model)
    if p is not None:require(type(p)is Prior and p.current(),"stale structural proposal")
    disjoint((target,guard)+(()if p is None else p.tapes))
    fx,fy,cx,cy,groups=source_data(target)
    gd,_=guard.arrays(8);gx,gy=gd["validate"]
    require(len(fx)>=64 and len(cx)>=128 and len(gx)>=128 and len(gd["fit"][0])==0,"target fit/cal and separate guard coverage required")
    require(not {tuple(x)for x in fx+0}&{tuple(x)for x in gx}and not {tuple(x)for x in cx}&{tuple(x)for x in gx},"guard cell overlap")
    global_support=all(set(map(int,np.unique(fx[:,i])))==set(range(n))for i,n in enumerate(SHAPE))
    def error(x,y):
        v=model.predict(x);valid=np.isfinite(v)&(v>=0)&(v<=1)
        return np.abs(v-y)if valid.all()else np.full(len(y),np.inf)
    efit=error(fx,fy);ecal=error(cx,cy);eguard=error(gx,gy)
    # Exact current independent guard source chain receipt proof per bucket.
    rows=[[]for _ in range(D)]
    for c in leaves(guard.roots[0]):rows[slot(c.cell)].append((c.cell,c.part,c.alphas[0].hex(),c.receipt_proof.hex()))
    table=[];report=[]
    for i,b in enumerate(DOMAINS):
        fm=slots(fx)==i;cm=slots(cx)==i;gm=slots(gx)==i
        nfit,ncal,nguard=int(fm.sum()),int(cm.sum()),int(gm.sum())
        ff=efit[fm];cc=ecal[cm];gg=eguard[gm]
        fmax=float(ff.max())if len(ff)else float("inf");cmax=float(cc.max())if len(cc)else float("inf")
        rank=int(math.ceil((nguard+1)*(1-DELTA)));q=float(np.sort(gg)[rank-1])if 0<rank<=nguard else float("inf")
        cov=all(set(map(int,np.unique(cx[cm,k])))==set(v)and set(map(int,np.unique(gx[gm,k])))==set(v)for k,v in enumerate(b.levels()))
        ok=bool(global_support and nfit>=8 and min(ncal,nguard)>=12 and cov and np.isfinite(ff).all()
                and ff.mean()<=CAL_MAE and fmax<=CAL_MAX and cmax<=EPS and q<=EPS)
        h=sha256(encode(sorted(rows[i]))).digest()
        table.append(WIRE.pack(int(ok),nfit,ncal,nguard,fmax,cmax,q,h))
        report.append(dict(domain=i,active=ok,fit=nfit,cal=ncal,guard=nguard,support=cov,
                           fit_max=fmax if np.isfinite(fmax)else None,cal_max=cmax if np.isfinite(cmax)else None,guard_q=q if np.isfinite(q)else None,rank=rank))
    metrics=dict(active=sum(v["active"]for v in report),domains=report,fit_count=len(fx),cal_count=len(cx),guard_count=len(gx),global_fit_support=global_support)
    if not metrics["active"]:return None,metrics
    pins=pin(target)+pin(guard);table=b"".join(table)
    l=Capability(model,target,guard,pins,table,b"");digest=sha256(l.packed()).digest()
    l=replace(l,digest=digest,admission=Admission(model,target,guard,pins,table,digest))
    size=heap(l,source_seen(model,target,guard));metrics.update(heap=size,wire=len(l.packed())+64)
    if size>BYTE_CAP:metrics["budget_refused"]=True;return None,metrics
    require(l.current(),"target qualification")
    return l,metrics
@dataclass(frozen=True,slots=True)
class ExactMemo:
    keys:bytes
    values:bytes
    def predict(self,x):
        keys=np.frombuffer(self.keys,dtype="<u2");v=np.frombuffer(self.values,dtype="<f8")
        m={int(k):float(y)for k,y in zip(keys,v,strict=True)}
        x=np.asarray(x);return np.asarray([m.get(int(k),np.nan)for k in np.ravel_multi_index(x.T,SHAPE)])
    def packed(self):return encode(["exact-fit-memo.v1",len(self.keys)])+self.keys+self.values
def compare(target,guard,a,b,seed):
    fx,fy,cx,cy,_=source_data(target);out={};caps={};specs={}
    def add(name,model,work,ms,fit_metrics=None):
        t=perf_counter();cap,m=qualify(model,target,guard);m.update(work=int(work),ms=ms,qualification_ms=(perf_counter()-t)*1000,fit_metrics=fit_metrics)
        out[name]=m;specs[name]=model
        if cap is not None:caps[name]=cap
    for name,p in (("transfer_matched",a),("transfer_mismatched",b)):
        t=perf_counter();s,w=local_spec(p.base,p.axis,fx,fy);op=Operator(p,s.blobs[p.axis])
        add(name,op,w,(perf_counter()-t)*1000)
    add("no_refit_prior",Operator(a,a.base.blobs[a.axis]),0,0.)
    for name,family,warm in (("cold_tt","tt",None),("warm_full_matched","tt",a.base),("warm_full_mismatched","tt",b.base),
                            ("target_cp","cp",None),("target_rule","rule",None),("target_memo","memo",None)):
        s,m=select(family,fx,fy,cx,cy,seed,warm=warm)
        if s is None:out[name]=dict(active=0,work=m["work"],ms=m["ms"],fit_metrics=m,reason="no target fit");continue
        model=WarmFull(a if name=="warm_full_matched"else b,s)if warm is not None else s
        add(name,model,m["work"],m["ms"],m)
    # Exact sparse fit exception lookup: disjoint cal/guard, no law.
    # Actual known facts stay available in HKB; not confused with inference.
    t=perf_counter();keys=np.ravel_multi_index(fx.T,SHAPE).astype("<u2").tobytes();memo=ExactMemo(keys,np.asarray(fy,dtype="<f8").tobytes())
    add("exact_fit_memo",memo,len(fx),(perf_counter()-t)*1000)
    out["exact_fit_memo"].update(known_fit=len(fx),cal_predictions=int(np.isfinite(memo.predict(cx)).sum()),
                                  guard_predictions=int(np.isfinite(memo.predict(guard.arrays(8)[0]["validate"][0])).sum()),spec_heap=heap(memo))
    return caps,out,specs
def predict(memory,req,feature,cap,history):
    owner=memory.owner
    def stop(status):return Result(status,feature)
    if not memory.current()or not memory.content_current():return stop("stale_memory")
    if len(req.target)!=7 or req.target[3]not in SCHEMA or SCHEMA[req.target[3]]!=(req.target[4],req.target[6]):return stop("unknown_role_or_relation")
    exact=recover(memory,req.target)
    if exact is not None and feature in exact[0]:
        level,p=exact[0][feature];return Result("observed_fact",feature,p,level,exact[1])
    if not history.current()or history.owner is not owner:return stop("stale_exception_index")
    if req.target in history.targets or history.overflow:return stop("revoked_disputed_or_unknown_exception")
    current=factual(owner,_probe(req.target))
    if current.evidence.status not in ("unknown","ungrounded")and current.evidence.pins:return stop("target_not_qualified")
    if feature!=8 or type(cap)is not Capability:return stop("no_qualified_target_law")
    if not cap.current():return stop("stale_target_or_prior")
    a=route(owner,req.first);b=route(owner,req.second)
    if a is None or b is None or not same(a.after,b.before):return stop("unqualified_prefix")
    p=prior_of(cap.model);training=(cap.target,cap.guard)+(()if p is None else p.tapes)
    if any(set(a.groups+b.groups).intersection(t._groups)for t in training):return stop("source_group_overlap")
    try:cell=coordinates(a.row,b.row,req.target,owner.roles)
    except ValueError:return stop("unknown_chain")
    if not cap.active(slot(cell)):return stop("target_domain_unqualified")
    recovered=recover(memory,req.second)
    if recovered is None or feature not in recovered[0]:return stop("unrecoverable_prefix")
    alpha=float(cap.model.predict(np.array([cell]))[0])
    if not np.isfinite(alpha)or not 0<=alpha<=1:return stop("law_outside_domain")
    val=np.asarray(recovered[0][feature][1]);q=tuple(map(float,(1-alpha)*val+alpha*np.roll(val,1)))
    row=WIRE.unpack_from(cap.table,slot(cell)*WIRE.size)
    return Result("hypothesis",feature,q,None,tuple(sorted(a.pins+b.pins)),cap.digest.hex(),row[6],alpha)
