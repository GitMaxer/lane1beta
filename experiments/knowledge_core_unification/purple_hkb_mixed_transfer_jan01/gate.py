"""One bounded packed mixed-target domain library. No source fact import.
Target-only model selection uses fit/selection-cal; independent guard cannot
switch prior, only admit/refuse. Domain handle never owns an old model.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from struct import Struct
from time import perf_counter
import math
import numpy as np
from ..hkb.contract import require,encode
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_deep_law_jan01.models import CAL_MAE,CAL_MAX,BYTE_CAP,select
from ..purple_hkb_patch_bank_jan01.bank import ALL,SHAPE,fit_edit,heap
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,D,OWN,slot,slots,stamps
from .library import Library,ObjectLibrary,reissue
EPS=1e-6;DELTA=.10;NONE=255;ZERO=bytes(32)
ROW=Struct("<BBIHHHff32s32s32s32s")
def row_at(table,i):return ROW.unpack_from(table,i*ROW.size)
def upper32(v):
    x=np.float32(v)
    return float(np.nextafter(x,np.float32(np.inf)))if float(x)<v else float(x)
def table_of(rows):
    # Guard thresholds are evaluated in FP64 before admission. Only store
    # conservative upward-rounded interval/error metadata in FP32.
    return b"".join(ROW.pack(*(r[:6]+(upper32(r[6]),upper32(r[7]))+r[8:]))for r in rows)
def operator(lib,fam,i,blob):
    base=lib.base(fam);k=lib.axis(fam);require(k==1 and len(blob)==32,"bounded context core slice")
    c=base.arrays()[k].copy();j=DOMAINS[i].constraints[1][1][0]
    c[:,j,:]=np.frombuffer(blob,dtype="<f8").reshape(2,2)
    blobs=list(base.blobs);blobs[k]=c.astype("<f8").tobytes();return replace(base,blobs=tuple(blobs))
def op_digest(lib,fam,i,blob):
    y=operator(lib,fam,i,blob).predict(ALL[OWN==i]).astype("<f8");return sha256(y.tobytes()).digest()
def errors(model,x,y):
    p=model.predict(x);return np.abs(p-y)if np.all(np.isfinite(p)&(p>=0)&(p<=1))else np.full(len(y),np.inf)
def full_support(x,i):
    return bool(len(x)and all(set(map(int,np.unique(x[:,k])))==set(v)for k,v in enumerate(DOMAINS[i].levels())))
def fit_proposal(lib,fam,i,x,y,cx,cy):
    if not lib.current(fam):return None,dict(ok=False,reason="source prior stale")
    if len(x)<8 or len(cx)<12 or not full_support(cx,i):return None,dict(ok=False,reason="insufficient target fit/cal")
    base=lib.base(fam);axis=lib.axis(fam);k=axis;cores=base.arrays();m=len(x)
    l=np.ones((m,1));r=np.ones((m,1))
    for j in range(k):l=np.einsum("ma,amb->mb",l,cores[j][:,x[:,j],:])
    for j in range(len(cores)-1,k,-1):r=np.einsum("amb,mb->ma",cores[j][:,x[:,j],:],r)
    A=np.einsum("ma,mb->mab",l,r).reshape(m,-1);sv=np.linalg.svd(A,compute_uv=False)
    rank=int(np.linalg.matrix_rank(A));ratio=float(sv[-1]/sv[0])if sv[0]else 0.
    if rank<A.shape[1]or ratio<1e-4:return None,dict(ok=False,reason="unidentifiable target slice",rank=rank,conditioning=ratio)
    # With explicit full-rank/conditioning gate, stable unregularized
    # least squares avoids ridge bias on a small identifiable slice.
    # No held or guard labels used to choose the solve.
    coef=np.linalg.lstsq(A,y-.5,rcond=None)[0];blob=np.asarray(coef,dtype="<f8").tobytes();work=m*A.shape[1]**2
    model=operator(lib,fam,i,blob)
    f=errors(model,x,y);c=errors(model,cx,cy)
    ok=bool(np.all(np.isfinite(f))and f.mean()<=CAL_MAE and f.max()<=CAL_MAX and np.all(np.isfinite(c))and c.max()<=EPS)
    metric=dict(ok=ok,fit=len(x),cal=len(cx),rank=rank,conditioning=ratio,work=int(work),fit_max=float(f.max())if np.isfinite(f).all()else None,
                cal_max=float(c.max())if np.isfinite(c).all()else None,cal_mae=float(c.mean())if np.isfinite(c).all()else None)
    return (blob if ok else None),metric
def guard_proposal(lib,fam,i,blob,x,y):
    if len(x)<12 or not full_support(x,i):return False,None
    e=errors(operator(lib,fam,i,blob),x,y);k=int(math.ceil((len(e)+1)*(1-DELTA)));q=float(np.sort(e)[k-1])if 0<k<=len(e)else float("inf")
    return bool(np.all(np.isfinite(e))and q<=EPS),q if np.isfinite(q)else None
def check_independent(library,target,guard):
    entities=set();groups=set();seen=set()
    for t in (target,guard)+library.tapes:
        require(t.current(),"stale source authority")
        require(id(t.owner)not in seen and not entities&set(t._entities)and not groups&set(t._groups),"source/target/guard not independent")
        seen.add(id(t.owner));entities|=set(t._entities);groups|=set(t._groups)

@dataclass(frozen=True,slots=True)
class Handle:
    gate:object
    i:int
    serial:int
    def current(self):
        try:return self.gate.handle_current(self)
        except (ValueError,TypeError,AttributeError):return False
@dataclass(frozen=True,slots=True)
class State:
    library:object
    table:bytes
    handles:tuple
    target_token:object
    guard_token:object
class Gate:
    __slots__=("actual","independent","state","_issued")
    def __init__(self,actual,independent,library):
        self.actual=actual;self.independent=independent
        require(actual.tape.current()and independent.tape.current()and library.intact(),"source complete mixed gate")
        # No cross-owner group or entity overlap between prior, target,
        # independent guard. Each source authority remains separate.
        check_independent(library,actual.tape,independent.tape)
        a=stamps(actual.tape);b=stamps(independent.tape)
        self._publish(State(library,table_of([(0,NONE,0,0,0,0,0.,0.,a[i],b[i],ZERO,ZERO)for i in range(D)]),tuple(None for i in range(D)),actual.tape.token,independent.tape.token))
    def _publish(self,state):self.state=state;self._issued=state
    @property
    def tape(self):return self.actual.tape
    @property
    def guard(self):return self.independent.tape
    def current(self):
        return self.state is self._issued and self.tape.current()and self.guard.current()and self.state.target_token is self.tape.token and self.state.guard_token is self.guard.token and self.state.library.intact()
    def size(self,state=None):
        lib=(self.state if state is None else state).library
        skip={id(self.actual),id(self.independent)}|{id(t)for t in lib.tapes}
        if state is None:return heap(self,skip)
        return heap(self,skip|{id(self.state)})+heap(state,skip|{id(self)})
    def active(self):return tuple(i for i,h in enumerate(self.state.handles)if h is not None and h.current())
    def handle_current(self,h):
        if not self.current()or type(h)is not Handle or h.gate is not self:return False
        r=row_at(self.state.table,h.i)
        return bool(self.state.handles[h.i]is h and r[0]and r[2]==h.serial and self.state.library.current(r[1])
                    and op_digest(self.state.library,r[1],h.i,r[11])==r[10])
    def alpha(self,cell):
        i=slot(cell);h=self.state.handles[i]
        if h is None or not h.current():return float("nan")
        r=row_at(self.state.table,i);return float(operator(self.state.library,r[1],i,r[11]).predict(np.asarray([cell]))[0])
    def predictions(self,x):
        x=np.asarray(x);out=np.full(len(x),np.nan)
        for i in self.active():
            m=slots(x)==i
            if m.any():
                r=row_at(self.state.table,i);out[m]=operator(self.state.library,r[1],i,r[11]).predict(x[m])
        return out
    def plan(self,indices=None,forced=None):
        require(self.current(),"stale target evidence")
        lib=self.state.library;check_independent(lib,self.tape,self.guard);data,_=self.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
        require(len(fx)>=64 and len(cx)>=128,"target fit and independent cal mandatory")
        indices=list(range(D))if indices is None else list(indices);out={};metrics={}
        for i in indices:
            fm=slots(fx)==i;cm=slots(cx)==i;choices=[];mm={}
            for f in (range(lib.n)if forced is None else (forced[i],)):
                blob,m=fit_proposal(lib,f,i,fx[fm],fy[fm],cx[cm],cy[cm]);mm[str(f)]=m
                if blob is not None:choices.append((m["cal_max"],f,blob,m))
            metrics[str(i)]=mm
            if choices:
                _,f,blob,m=min(choices,key=lambda v:v[:2]);out[i]=(f,blob,m)
        return out,metrics
    def _project(self,proposals,indices):
        # Fixed-size metadata and projected handles; no guard labels read.
        old=self.state;rows=[];hs=[]
        for i in range(D):
            r=row_at(old.table,i)
            if i in proposals:
                f,blob,m=proposals[i];rows.append((1,f,r[2]+1,m["fit"],m["cal"],0,m["cal_max"],0.,r[8],r[9],ZERO,blob));hs.append(Handle(self,i,r[2]+1))
            elif i in indices:rows.append((0,r[1],r[2]+1,0,0,0,0.,0.,r[8],r[9],ZERO,ZERO));hs.append(None)
            else:rows.append(r);hs.append(old.handles[i])
        return State(old.library,table_of(rows),tuple(hs),old.target_token,old.guard_token)
    def admit(self,indices=None,forced=None):
        t=perf_counter();indices=list(range(D))if indices is None else list(indices)
        proposals,metrics=self.plan(indices,forced);preselected={str(i):p[0]for i,p in proposals.items()}
        old=self.state;project=self._project(proposals,indices);projected=self.size(project)
        if projected>BYTE_CAP:
            # Priority determined from actual target fit/cal only; never
            # choose a more favorable subset after reading guard labels.
            order=sorted(proposals,key=lambda i:(proposals[i][2]["cal"],-proposals[i][2]["cal_max"],i))
            while proposals and self.size(project)>BYTE_CAP:
                proposals.pop(order.pop(0));project=self._project(proposals,indices)
        if self.size(project)>BYTE_CAP:return dict(admitted=False,reason="library+metadata cap",projected=projected,fit_cal=metrics,preselected=preselected)
        require(self.guard is not None and self.guard.current(),"independent target guard mandatory")
        gd,_=self.guard.arrays(8);gx,gy=gd["validate"];require(len(gx)>=128 and not len(gd["fit"][0]),"independent guard count")
        td,_=self.tape.arrays(8);coords={tuple(x)for p in ("fit","validate")for x in td[p][0]};require(not coords&{tuple(x)for x in gx},"guard cell overlap")
        rows=[];hs=[];guards={}
        for i in range(D):
            r=row_at(old.table,i)
            if i in proposals:
                f,blob,m=proposals[i];gm=slots(gx)==i;ok,q=guard_proposal(old.library,f,i,blob,gx[gm],gy[gm])
                guards[str(i)]=dict(prior=f,active=ok,guard=int(gm.sum()),q=q)
                rows.append((int(ok),f,r[2]+1,m["fit"],m["cal"],int(gm.sum()),m["cal_max"],q or 0.,r[8],r[9],op_digest(old.library,f,i,blob)if ok else ZERO,blob if ok else ZERO))
                hs.append(Handle(self,i,r[2]+1)if ok else None)
            elif i in indices:
                gm=slots(gx)==i;rows.append((0,r[1],r[2]+1,0,0,int(gm.sum()),0.,0.,r[8],r[9],ZERO,ZERO));hs.append(None)
            else:rows.append(r);hs.append(old.handles[i])
        new=State(old.library,table_of(rows),tuple(hs),old.target_token,old.guard_token)
        joint=heap((old,new),{id(self),id(self.actual),id(self.independent)}|{id(t)for t in old.library.tapes})
        require(self.size(new)<=BYTE_CAP and joint<=2*BYTE_CAP,"mixed domain cap")
        self._publish(new)
        require(self.size()<=BYTE_CAP,"published mixed cap")
        for i,h in enumerate(old.handles):
            if i not in indices and h is not None:require(self.state.handles[i]is h and h.current(),"unaffected mixed handle")
        return dict(admitted=True,preselected=preselected,fit_cal=metrics,guard=guards,active=list(self.active()),heap=self.size(),projected=projected,
                    joint_heap=joint,work=sum(m.get("work",0)for mm in metrics.values()for m in mm.values()),wall_ms=(perf_counter()-t)*1000)
    def invalidate_sources(self):
        """Actual source priors independently current; no caller touched list."""
        old=self.state;rows=[];hs=[];affected=[]
        for i,h in enumerate(old.handles):
            r=row_at(old.table,i)
            if r[1]!=NONE and not old.library.current(r[1]):
                affected.append(i);rows.append((0,r[1],r[2]+1,0,0,0,0.,0.,r[8],r[9],ZERO,ZERO));hs.append(None)
            else:rows.append(r);hs.append(h)
        self._publish(replace(old,table=table_of(rows),handles=tuple(hs)))
        for i,h in enumerate(old.handles):
            if i not in affected and h is not None:require(self.state.handles[i]is h and h.current(),"unrelated source capability changed")
        return affected
    def replace_prior(self,i,new):
        require(type(self.state.library)is Library,"packed source library")
        old=self.state;affected=[j for j in range(D)if row_at(old.table,j)[1]==i]
        require(all(old.handles[j]is None for j in affected),"invalidate prior before reissue")
        lib=reissue(old.library,i,new);check_independent(lib,self.tape,self.guard)
        require(all(lib.entry(j)==old.library.entry(j)for j in range(lib.n)if j!=i),"other packed prior entry changed")
        self._publish(replace(old,library=lib))
        for j,h in enumerate(old.handles):
            if j not in affected and h is not None:require(self.state.handles[j]is h and h.current(),"other prior changed")
        return affected
    def transact(self,which,ops):
        require(self.current()and which in ("target","guard"),"unobserved target/guard source update")
        old=self.state;g=self.actual if which=="target"else self.independent
        result=g.transact(ops);check_independent(old.library,self.tape,self.guard);t=stamps(self.tape);v=stamps(self.guard);rows=[];hs=[];affected=[]
        for i,h in enumerate(old.handles):
            r=row_at(old.table,i)
            if t[i]!=r[8]or v[i]!=r[9]:
                affected.append(i);rows.append((0,r[1],r[2]+1,0,0,0,0.,0.,t[i],v[i],ZERO,ZERO));hs.append(None)
            else:rows.append(r);hs.append(h)
        self._publish(State(old.library,table_of(rows),tuple(hs),self.tape.token,self.guard.token))
        for i,h in enumerate(old.handles):
            if i not in affected and h is not None:require(self.state.handles[i]is h and h.current(),"unaffected target/guard domain")
        return affected,result
