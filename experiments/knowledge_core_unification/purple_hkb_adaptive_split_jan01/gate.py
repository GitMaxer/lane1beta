"""Packed active-leaf split gate. Only candidate fit/cal selects a split.
No incompatible law averaging; independent guard can only refuse.
Actual target/guard/source receipt proof; inactive leaves have no model.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from struct import Struct
from time import perf_counter
import math
import numpy as np
from ..hkb.contract import require,encode
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_deep_law_jan01.models import CAL_MAE,CAL_MAX,BYTE_CAP
from ..purple_hkb_patch_bank_jan01.bank import ALL,SHAPE,heap
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,D,OWN,slot,slots
from ..purple_hkb_mixed_transfer_jan01.gate import EPS,DELTA,errors,operator,upper32,check_independent
from ..purple_hkb_mixed_transfer_jan01.library import Library,reissue
from .fixture import CANDIDATES
# Each active row is parent, axis (NONE means whole parent), mask, side,
# source prior, fit/cal/guard counts (<=255), conservative errors, full hashes.
# In-process capability revocation uses exact State and Handle object identity;
# no redundant integer serial or hidden old Spec is retained.
NONE=255;ROW=Struct("<BBBBBBBBff32s32s32s32s");ZERO=bytes(32)
WHOLE=(NONE,0)
def mask_for(x,i,k=NONE,m=0,v=0):
    a=slots(x)==i
    return a if k==NONE else a&(((m>>x[:,k])&1)==(1-v))
def all_cells(i,k=NONE,m=0,v=0):return ALL[mask_for(ALL,i,k,m,v)]
def domain_levels(i,k,m,v):
    x=all_cells(i,k,m,v)
    return tuple(set(map(int,np.unique(x[:,j])))for j in range(len(SHAPE)))
def full_support(x,i,k,m,v):return bool(len(x)and all(set(map(int,np.unique(x[:,j])))==a for j,a in enumerate(domain_levels(i,k,m,v))))
def proof(tape,i,k,m,v):
    rows=[(c.cell,c.part,c.alphas[0].hex(),c.receipt_proof.hex())for c in leaves(tape.roots[0])if slot(c.cell)==i and (k==NONE or int(not (m>>c.cell[k]&1))==v)]
    return sha256(encode(sorted(rows))).digest()
def digest(lib,fam,i,k,m,v,blob):
    return sha256(operator(lib,fam,i,blob).predict(all_cells(i,k,m,v)).astype("<f8").tobytes()).digest()
def pack(rows):return b"".join(ROW.pack(*(r[:8]+(upper32(r[8]),upper32(r[9]))+r[10:]))for r in rows)
def unpack(table):return tuple(ROW.iter_unpack(table))
def key(r):return r[:4]
def fit(lib,fam,i,k,m,v,x,y,cx,cy):
    if not lib.current(fam):return None,dict(ok=False,reason="source stale")
    if len(x)<(8 if k==NONE else 6)or len(cx)<12 or not full_support(cx,i,k,m,v):return None,dict(ok=False,reason="insufficient fit/cal",fit=len(x),cal=len(cx))
    base=lib.base(fam);cores=base.arrays();axis=lib.axis(fam);n=len(x);l=np.ones((n,1));r=np.ones((n,1))
    for j in range(axis):l=np.einsum("ma,amb->mb",l,cores[j][:,x[:,j],:])
    for j in range(len(cores)-1,axis,-1):r=np.einsum("amb,mb->ma",cores[j][:,x[:,j],:],r)
    A=np.einsum("ma,mb->mab",l,r).reshape(n,-1);sv=np.linalg.svd(A,compute_uv=False);rank=int(np.linalg.matrix_rank(A));ratio=float(sv[-1]/sv[0])if sv[0]else 0.
    if rank<A.shape[1]or ratio<1e-4:return None,dict(ok=False,reason="unidentifiable slice",rank=rank,conditioning=ratio)
    blob=np.asarray(np.linalg.lstsq(A,y-.5,rcond=None)[0],dtype="<f8").tobytes();model=operator(lib,fam,i,blob)
    f=errors(model,x,y);c=errors(model,cx,cy)
    ok=bool(np.all(np.isfinite(f))and f.mean()<=CAL_MAE and f.max()<=CAL_MAX and np.all(np.isfinite(c))and c.max()<=EPS)
    metric=dict(ok=ok,fit=len(x),cal=len(cx),rank=rank,conditioning=ratio,work=int(n*A.shape[1]**2),fit_max=float(f.max())if np.isfinite(f).all()else None,cal_max=float(c.max())if np.isfinite(c).all()else None)
    return blob if ok else None,metric
def guard(lib,fam,i,k,m,v,blob,x,y):
    if len(x)<12 or not full_support(x,i,k,m,v):return False,None
    e=errors(operator(lib,fam,i,blob),x,y);rank=int(math.ceil((len(e)+1)*(1-DELTA)));q=float(np.sort(e)[rank-1])if 0<rank<=len(e)else float("inf")
    return bool(np.all(np.isfinite(e))and q<=EPS),q if np.isfinite(q)else None
@dataclass(frozen=True,slots=True)
class Handle:
    owner:object
    idx:int # packed stable leaf slot parent*2+side
    def current(self):
        try:return self.owner.handle_current(self)
        except (ValueError,TypeError,AttributeError):return False
@dataclass(frozen=True,slots=True)
class State:
    library:object
    table:bytes
    layout:bytes # 2 bytes/parent, inactive layouts explicitly persist
    active_handles:tuple # sparse, no inactive slots or old model references
    def at(self,idx):
        return next((h for h in self.active_handles if h.idx==idx),None)
    @property
    def handles(self):
        # Transient diagnostic indexed view, never retained by the gate.
        return tuple(self.at(i)for i in range(2*D))
    target_token:object
    guard_token:object
class Gate:
    __slots__=("actual","independent","state","_issued")
    def __init__(self,actual,independent,lib):
        self.actual=actual;self.independent=independent
        require(actual.tape.current()and independent.tape.current()and lib.intact(),"source complete split")
        check_independent(lib,actual.tape,independent.tape)
        self._publish(State(lib,b"",bytes(WHOLE)*D,(),actual.tape.token,independent.tape.token))
    def _publish(self,s):self.state=s;self._issued=s
    @property
    def tape(self):return self.actual.tape
    @property
    def guard(self):return self.independent.tape
    def current(self):return self.state is self._issued and self.tape.current()and self.guard.current()and self.state.target_token is self.tape.token and self.state.guard_token is self.guard.token and self.state.library.intact()
    def size(self,state=None):
        skip={id(self.actual),id(self.independent)}|{id(t)for t in self.state.library.tapes}
        return heap(self,skip)if state is None else heap(self,skip|{id(self.state)})+heap(state,skip|{id(self)})
    def layout(self,i):return tuple(self.state.layout[2*i:2*i+2])
    def row(self,idx):
        for r in unpack(self.state.table):
            if r[0]*2+r[3]==idx:return r
        return None
    def locate(self,cell):
        i=slot(cell);k,m=self.layout(i);return self.state.at(i*2+(int(not(m>>cell[k]&1))if k!=NONE else 0))
    def handle_current(self,h):
        if not self.current()or type(h)is not Handle or h.owner is not self or self.state.at(h.idx)is not h:return False
        r=self.row(h.idx)
        return bool(r is not None and self.state.library.current(r[4])and r[12]==digest(self.state.library,r[4],*r[:4],r[13]))
    def alpha(self,cell):
        h=self.locate(cell)
        if h is None or not h.current():return float("nan")
        r=self.row(h.idx);return float(operator(self.state.library,r[4],r[0],r[13]).predict(np.asarray([cell]))[0])
    def predictions(self,x):
        x=np.asarray(x);out=np.full(len(x),np.nan)
        for r in unpack(self.state.table):
            h=self.state.at(r[0]*2+r[3]);m=mask_for(x,*r[:4])
            if h is not None and h.current()and m.any():out[m]=operator(self.state.library,r[4],r[0],r[13]).predict(x[m])
        return out
    def plan(self,parents=None,allow_split=True,force_layout=False,only=None):
        require(self.current(),"stale target evidence");check_independent(self.state.library,self.tape,self.guard)
        data,_=self.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
        require(len(fx)>=64 and len(cx)>=128,"target fit/cal floor")
        parents=list(range(D))if parents is None else list(parents);lib=self.state.library;proposals={};metrics={};layouts={}
        for i in parents:
            mm={};valid=[];partial={}
            cand=(self.layout(i),)if force_layout else (WHOLE,)+tuple((k,m)for k,m in CANDIDATES if allow_split and len(domain_levels(i,k,m,0)[k])and len(all_cells(i,k,m,1)))
            for k,m in cand:
                parts=(0,)if k==NONE else (0,1);choices=[];detail={}
                for v in parts:
                    a=mask_for(fx,i,k,m,v);b=mask_for(cx,i,k,m,v);opts=[]
                    for f in range(lib.n):
                        blob,fm=fit(lib,f,i,k,m,v,fx[a],fy[a],cx[b],cy[b]);detail[f"{v}:{f}"]=fm
                        if blob is not None:opts.append((fm["cal_max"],f,blob,fm))
                    if opts:
                        _,f,blob,fm=min(opts,key=lambda x:x[:2]);choices.append((v,f,blob,fm))
                mm[f"{k}:{m}"]=detail;partial[(k,m)]=choices
                if len(choices)==len(parts) and (k==NONE or len({v[1]for v in choices})==2):
                    # Prefer whole parent first, then smallest independent
                    # cal error. Split must distinguish two different laws.
                    valid.append((len(parts),max(v[3]["cal_max"]for v in choices),k,m,choices))
                    if k==NONE:break  # whole parent already qualified; no need to split
            if valid:
                _,_,k,m,cs=min(valid,key=lambda x:x[:4]);proposals.update({(i,k,m,v):(f,blob,fm)for v,f,blob,fm in cs});layouts[i]=(k,m)
            elif force_layout:
                # After known split, fit each still-supported leaf separately,
                # never merge/average when a sibling loses evidence.
                k,m=self.layout(i)
                for v,f,blob,fm in partial[(k,m)]:
                    if only is None or i*2+v in only:proposals[(i,k,m,v)]=(f,blob,fm)
                layouts[i]=(k,m)
            metrics[str(i)]=mm
        if only is not None:
            proposals={k:v for k,v in proposals.items()if k[0]*2+k[3]in only}
        return proposals,layouts,metrics
    def _construct(self,old,proposals,parents,layouts,guard_data=None,only=None):
        rows=[];hs=list(old.handles);layout=bytearray(old.layout)
        touched=set(i*2+v for i in parents for v in (0,1))if only is None else set(only)
        for r in unpack(old.table):
            if r[0]*2+r[3]not in touched:rows.append(r)
        for z in touched:hs[z]=None
        for i,km in layouts.items():layout[2*i:2*i+2]=bytes(km)
        metrics={}
        for leaf,(f,blob,m)in sorted(proposals.items()):
            i,k,b,v=leaf;idx=i*2+v;n=0;q=0.;ok=True
            if guard_data is not None:
                gx,gy=guard_data;g=mask_for(gx,*leaf);n=int(g.sum());ok,q=guard(old.library,f,*leaf,blob,gx[g],gy[g])
                metrics[str(idx)]=dict(prior=f,active=ok,guard=n,q=q)
            if ok:
                require(max(m["fit"],m["cal"],n)<=255,"bounded leaf count")
                rows.append((*leaf,f,m["fit"],m["cal"],n,m["cal_max"],q or 0.,proof(self.tape,*leaf),(proof(self.guard,*leaf)if guard_data is not None else ZERO),digest(old.library,f,*leaf,blob),blob))
                hs[idx]=Handle(self,idx)
        rows.sort(key=lambda r:r[0]*2+r[3])
        return State(old.library,pack(rows),bytes(layout),tuple(h for h in hs if h is not None),old.target_token,old.guard_token),metrics
    def admit(self,parents=None,allow_split=True,force_layout=False,only=None):
        t=perf_counter();parents=list(range(D))if parents is None else list(parents);old=self.state
        proposals,layouts,metrics=self.plan(parents,allow_split,force_layout,only);pre={str(k):v[0]for k,v in proposals.items()}
        project,_=self._construct(old,proposals,parents,layouts,None,only);projected=self.size(project)
        if projected>BYTE_CAP:
            # Drop complete new parent proposals by target-only priority.
            # Do not turn an infeasible 2-leaf split into a post-hoc best leaf.
            order=sorted({leaf[0]for leaf in proposals},key=lambda i:(sum(v[2]["cal"]for k,v in proposals.items()if k[0]==i),-max(v[2]["cal_max"]for k,v in proposals.items()if k[0]==i),i))
            while proposals and self.size(project)>BYTE_CAP:
                i=order.pop(0);proposals={k:v for k,v in proposals.items()if k[0]!=i};project,_=self._construct(old,proposals,parents,layouts,None,only)
        require(self.size(project)<=BYTE_CAP,"base split gate cap")
        gd,_=self.guard.arrays(8);gx,gy=gd["validate"];require(len(gx)>=128 and not len(gd["fit"][0]),"independent guard floor")
        td,_=self.tape.arrays(8);require(not {tuple(x)for p in ("fit","validate")for x in td[p][0]}&{tuple(x)for x in gx},"guard cell overlap")
        new,gm=self._construct(old,proposals,parents,layouts,(gx,gy),only);joint=heap((old,new),{id(self),id(self.actual),id(self.independent)}|{id(t)for t in old.library.tapes})
        require(self.size(new)<=BYTE_CAP and joint<=2*BYTE_CAP,"split gate cap")
        self._publish(new)
        require(self.size()<=BYTE_CAP,"published split gate cap")
        return dict(preselected=pre,layouts={str(k):v for k,v in layouts.items()},guard=gm,active=[h.idx for h in new.handles if h is not None],projected=projected,heap=self.size(),joint_heap=joint,
                    fit_cal=metrics,work=sum(v.get("work",0)for m in metrics.values()for z in m.values()for v in z.values()),wall_ms=(perf_counter()-t)*1000)
    def transact(self,which,ops):
        require(self.current()and which in ("target","guard"),"stale source authority")
        old=self.state;g=self.actual if which=="target"else self.independent
        result=g.transact(ops);check_independent(old.library,self.tape,self.guard)
        rows=[];hs=list(old.handles);affected=[]
        for r in unpack(old.table):
            if r[10]!=proof(self.tape,*r[:4])or r[11]!=proof(self.guard,*r[:4]):
                i=r[0]*2+r[3];affected.append(i);hs[i]=None
            else:rows.append(r)
        self._publish(replace(old,table=pack(rows),active_handles=tuple(h for h in hs if h is not None),target_token=self.tape.token,guard_token=self.guard.token))
        for i,h in enumerate(old.handles):
            if i not in affected and h is not None:require(self.state.handles[i]is h and h.current(),"unaffected leaf changed")
        return affected,result
    def invalidate_sources(self):
        old=self.state;rows=[];hs=list(old.handles);affected=[]
        for r in unpack(old.table):
            if not old.library.current(r[4]):
                i=r[0]*2+r[3];affected.append(i);hs[i]=None
            else:rows.append(r)
        self._publish(replace(old,table=pack(rows),active_handles=tuple(h for h in hs if h is not None)))
        return affected
    def replace_prior(self,i,new):
        old=self.state;require(all(r[4]!=i for r in unpack(old.table)),"invalidate affected prior first")
        lib=reissue(old.library,i,new);check_independent(lib,self.tape,self.guard)
        require(all(lib.entry(j)==old.library.entry(j)for j in range(lib.n)if j!=i),"other prior entry changed")
        self._publish(replace(old,library=lib))
