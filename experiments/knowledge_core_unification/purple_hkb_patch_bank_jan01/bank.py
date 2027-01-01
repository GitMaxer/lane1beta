"""Bounded flat TT correction bank. Newest mask owns each cell, no nested Specs.
The bank is non-authoritative; every current domain has a receipt-sample proof.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..hkb.contract import encode,require
from ..purple_hkb_deep_law_jan01.models import SHAPE,CENTER,CAL_MAE,CAL_MAX,WORK_CAP,BYTE_CAP,tt_forward,solve,select
from ..purple_hkb_fast_tape_jan01.tape import leaves,sem,prov
from ..purple_hkb_fast_tape_jan01.law import TapeLaw,admit
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_hkb_local_tt_jan01.patch import Block,infer_block
N=int(np.prod(SHAPE));BITS=N//8;CAP=4;ROOT_CAP=2_000_000
TX_LAW_CAP=2*BYTE_CAP
ALL=np.stack(np.unravel_index(np.arange(N),SHAPE),axis=1)
def mask_bytes(mask):return np.packbits(mask).tobytes()
def mask_array(b):return np.unpackbits(np.frombuffer(b,dtype=np.uint8)).astype(bool)
def ids(x):return np.ravel_multi_index(np.asarray(x).T,SHAPE)
def cover_bytes(block):return mask_bytes(block.mask(ALL))
def intersect(a,b):return bytes(x&y for x,y in zip(a,b,strict=True))
def except_mask(a,b):return bytes(x&~y for x,y in zip(a,b,strict=True))
def proof(root,mask,fi=0):
    allowed=mask_array(mask);rows=[]
    for c in leaves(root):
        if allowed[np.ravel_multi_index(c.cell,SHAPE)]:
            rows.append((c.cell,c.part,c.alphas[fi].hex(),c.receipt_proof.hex()))
    return sha256(encode(sorted(rows))).digest(),len(rows)
@dataclass(frozen=True,slots=True)
class Edit:
    # Compact categorical mask is a tuple of allowed level bit masks. Full
    # Cartesian cell ownership materialized transiently, not cached.
    levels:bytes
    axis:int # -1 = abstain, -2 = exact sparse fit memo
    core:bytes
    receipt:bytes=b""
    support:bytes=b"" # empty iff all declared axis levels covered by fit
    def mask(self,x):
        a=np.ones(len(x),dtype=bool)
        for i,v in enumerate(self.levels):a&=((int(v)>>x[:,i])&1).astype(bool)
        return a
    def packed(self):return self.levels+bytes([self.axis+2,len(self.support)])+self.support+len(self.core).to_bytes(2,"little")+self.core+self.receipt
def levels(block):return bytes(sum(1<<int(j)for j in lev)for lev in block.levels())
@dataclass(frozen=True,slots=True)
class Bank:
    base:object
    edits:tuple
    base_receipt:bytes=b""
    @property
    def family(self):return "bounded-bank"
    @property
    def rank(self):return self.base.rank
    def packed(self):
        return encode(["flat-patch-bank.v1",len(self.edits),len(self.base.packed())])+self.base.packed()+self.base_receipt+b"".join(v.packed()for v in self.edits)
    def predict(self,x):
        x=np.asarray(x);out=self.base.predict(x);cores=self.base.arrays()
        for e in self.edits:
            m=e.mask(x)
            if not m.any():continue
            if e.support:
                ok=m.copy()
                for i,v in enumerate(e.support):ok&=((int(v)>>x[:,i])&1).astype(bool)
                out[m&~ok]=np.nan;m=ok
            if e.axis==-1:out[m]=np.nan
            elif e.axis==-2:
                dtype=np.dtype([("key","<u2"),("value","<f8")]);items=np.frombuffer(e.core,dtype=dtype)
                known={int(v["key"]):float(v["value"])for v in items}
                out[m]=[known.get(int(j),np.nan)for j in ids(x[m])]
            else:
                k=e.axis;shape=cores[k].shape
                lv=[j for j in range(shape[1])if e.levels[k]&(1<<j)]
                c=cores[k].copy();vals=np.frombuffer(e.core,dtype="<f8").reshape(len(lv),shape[0],shape[2])
                for j,v in zip(lv,vals):c[:,j,:]=v
                cc=list(cores);cc[k]=c;out[m]=CENTER+tt_forward(cc,x[m])
        return out
    def masks(self):
        remaining=bytes([255])*BITS;result=[]
        for e in reversed(self.edits):
            m=mask_bytes(e.mask(ALL));result.append(intersect(m,remaining));remaining=except_mask(remaining,m)
        return (remaining,*reversed(result))
    def certify(self,root):
        masks=self.masks();new=[]
        for e,m in zip(self.edits,masks[1:],strict=True):
            if any(m):new.append(replace(e,receipt=proof(root,m)[0]))
        return Bank(self.base,tuple(new),proof(root,masks[0])[0])
    def check_receipts(self,root):
        return self==self.certify(root)
def compact(bank):
    if not bank.edits:return bank
    axes={e.axis for e in bank.edits}
    if len(axes)!=1 or any(k<0 for k in axes):return None
    k=next(iter(axes));cores=bank.base.arrays();c=cores[k].copy()
    for e in bank.edits:
        if e.support or any(i!=k and v!=(1<<n)-1 for i,(v,n)in enumerate(zip(e.levels,SHAPE))):return None
        lv=[j for j in range(c.shape[1])if e.levels[k]&(1<<j)]
        vals=np.frombuffer(e.core,dtype="<f8").reshape(len(lv),c.shape[0],c.shape[2])
        for j,v in zip(lv,vals):c[:,j,:]=v
    blobs=list(bank.base.blobs);blobs[k]=c.astype("<f8").tobytes()
    new=Bank(replace(bank.base,blobs=tuple(blobs)),())
    require(np.array_equal(new.predict(ALL),bank.predict(ALL),equal_nan=True),"compaction exact")
    return new
def compact_prefix(bank):
    # Compact any longest prefix of compatible whole-axis edits. Later
    # conditional or refusal edits remain absolute overrides. Exhaustive
    # exact equality on the fixed 2048-cell categorical support is required.
    for n in range(len(bank.edits),0,-1):
        try:head=compact(Bank(bank.base,bank.edits[:n]))
        except ValueError:continue
        if head is None:continue
        result=Bank(head.base,bank.edits[n:])
        if np.array_equal(result.predict(ALL),bank.predict(ALL),equal_nan=True):return result
    return None
def fit_edit(base,block,x,y,axis):
    cores=base.arrays();m=len(x);k=axis;l=np.ones((m,1));r=np.ones((m,1))
    for j in range(k):l=np.einsum("ma,amb->mb",l,cores[j][:,x[:,j],:])
    for j in range(len(cores)-1,k,-1):r=np.einsum("amb,mb->ma",cores[j][:,x[:,j],:],r)
    A=np.einsum("ma,mb->mab",l,r).reshape(m,-1)
    lv=block.levels()[k];values=[]
    for j in lv:
        mask=x[:,k]==j
        if not mask.any():raise ValueError("unobserved slice level")
        values.append(solve(A[mask],y[mask]-CENTER).reshape(cores[k].shape[0],cores[k].shape[2]))
    support=bytes(sum(1<<int(v)for v in np.unique(x[:,i]))for i in range(len(SHAPE)))
    scope=levels(block)
    return Edit(scope,axis,np.array(values,dtype="<f8").tobytes(),support=b""if support==scope else support),m*A.shape[1]**2
def evaluate(candidate,old,block,x,y,scope=False):
    pred=candidate.predict(x);prev=old.predict(x);inside=block.mask(x);outside=~inside
    # Existing unknown cells must stay unknown outside current changed block;
    # previously qualified cells remain calibrated independently.
    old_known=np.isfinite(prev);valid=np.isfinite(pred)&(pred>=0)&(pred<=1)
    def stats(sel):
        m=sel&valid;err=np.abs(y[m]-pred[m]);return dict(n=int(sel.sum()),pred=int(m.sum()),mae=float(err.mean())if len(err)else None,max=float(err.max())if len(err)else None)
    a=stats(inside);b=stats(outside&old_known)
    def ok(s):return s["pred"]==s["n"] and s["n"]>=12 and s["mae"]<=CAL_MAE and s["max"]<=CAL_MAX
    exact=int(np.sum((pred[outside]==prev[outside])|(np.isnan(pred[outside])&np.isnan(prev[outside]))))
    delta=max(np.abs(pred[outside&old_known]-prev[outside&old_known]),default=0.)
    retained=bool(np.all(~valid[outside&~old_known]) and np.isfinite(delta) and delta<=1e-6 and np.all(valid[outside&old_known]))
    passed=bool(ok(b) and retained and ((a["pred"]==0 and np.all(np.isnan(pred[inside])))if scope else ok(a)))
    return dict(inside=a,outside=b,outside_n=int(outside.sum()),outside_exact=exact,outside_max_delta=float(delta),admitted=passed)
def compare(tape,old,block,prior_root,seed):
    require(type(old)is TapeLaw and old.tape is tape and old.intact() and tape.current() and sem(prior_root)==old.semantic and prov(prior_root)==old.provenance,"invalid baseline")
    root=tape.roots[0];chg=cover_bytes(block);out=except_mask(bytes([255])*BITS,chg)
    require(proof(prior_root,out)==proof(root,out),"outside source changed")
    oldbank=old.spec if type(old.spec)is Bank else Bank(old.spec,()).certify(prior_root)
    require(oldbank.check_receipts(prior_root),"old domain source proof mismatch")
    data,groups=tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"];inside=block.mask(fx);x=fx[inside];y=fy[inside]
    require(len(x)>=24,"insufficient fit")
    result={};laws={}
    support=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(len(SHAPE)))
    seen=set();heap(tape,seen);oldroot_bytes=heap(prior_root,seen)
    require(oldroot_bytes<=ROOT_CAP,"bounded transactional prior root")
    def put(label,spec,work,ms,scope=False):
        pt=perf_counter()
        if type(spec)is Bank:spec=spec.certify(root)
        metric=evaluate(spec,old.spec,block,cx,cy,scope)
        metric.update(work=int(work),ms=ms,spec_heap=heap(spec),old_root_extra_bytes=oldroot_bytes)
        # Each retained old ownership partition is separately checked.
        pv=spec.predict(cx);ov=old.spec.predict(cx);protected=[]
        for m in oldbank.masks():
            rows=mask_array(m)[ids(cx)] & ~block.mask(cx)
            good=rows&np.isfinite(ov);e=np.abs(pv[good]-cy[good])
            valid=bool(np.all(np.isnan(pv[rows&~np.isfinite(ov)])) and np.all(np.isfinite(pv[good])) and
                       (not len(e) or (e.mean()<=CAL_MAE and e.max()<=CAL_MAX)))
            protected.append(dict(n=int(rows.sum()),known=int(good.sum()),gate=valid))
        metric["protected_domains"]=protected
        if not all(m["gate"]for m in protected):metric["admitted"]=False
        if work>WORK_CAP or (type(spec)is Bank and len(spec.edits)>CAP):
            metric.update(admitted=False,budget_refused=True)
        if metric["admitted"]:
            cv=spec.predict(cx);fv=spec.predict(fx);m=np.isfinite(cv);err=np.abs(cv[m]-cy[m])
            try:
                law=admit(tape,8,spec,float(err.mean()),float(err.max()),int(np.isfinite(fv).sum()),int(m.sum()),groups,support)
                joint=heap((old,law),{id(tape)})
                require(joint<=TX_LAW_CAP,"bounded transactional prior and candidate law")
                laws[label]=law;metric.update(heap=heap(law,{id(tape)}),wire=len(law.packed())+64,
                                               transaction_law_heap=joint,transaction_extra_heap=joint+oldroot_bytes,
                                               edit_count=len(spec.edits)if type(spec)is Bank else 0)
            except ValueError:metric.update(admitted=False,budget_refused=True)
        metric["certification_and_cal_ms"]=(perf_counter()-pt)*1000
        result[label]=metric
    t=perf_counter();choices=[];cost=0
    for axis in range(len(SHAPE)):
        try:e,w=fit_edit(oldbank.base,block,x,y,axis)
        except ValueError:continue
        cost+=w;b=Bank(oldbank.base,oldbank.edits+(e,));m=evaluate(b,old.spec,block,cx,cy)
        choices.append((not m["admitted"],m["inside"]["max"]if m["inside"]["max"] is not None else 100.,axis,b))
    if choices:
        # On equal scientific gate, prefer geometrically compactable
        # whole-axis edits, then exact calibration error. No held selection.
        compactable=[]
        for failed,err,ax,b in choices:
            c=compact_prefix(b)
            if c is not None:compactable.append((failed,err,ax,c))
        best=min(choices,key=lambda a:(a[0],a[2] not in {v[2]for v in compactable if not v[0]},heap(a[3]),a[1],a[2]))[3]
        put("flat-slice",best,cost,(perf_counter()-t)*1000)
        if compactable:
            c=min(compactable,key=lambda a:(a[0],heap(a[3]),a[1],a[2]))[3]
            put("exact-compaction",c,cost,(perf_counter()-t)*1000)
    # Exact sparse coefficient lookup control, not an observed fact.
    # Fit addresses and calibration addresses are independently disjoint.
    t=perf_counter();items=np.zeros(len(x),dtype=[("key","<u2"),("value","<f8")])
    items["key"]=ids(x);items["value"]=y
    remaining=max(0,BYTE_CAP-heap(oldbank)-900);n=min(len(items),remaining//items.dtype.itemsize)
    put("local-exact-memo",Bank(oldbank.base,oldbank.edits+(Edit(levels(block),-2,items[:n].tobytes()),)),n,(perf_counter()-t)*1000)
    # Scope is explicit, never old stale hypothesis hiding under new edit.
    scope=Bank(oldbank.base,oldbank.edits+(Edit(levels(block),-1,b""),))
    put("scope-abstain",scope,0,0.,True)
    scope_compact=compact_prefix(scope)
    if scope_compact is not None:put("compact-scope-abstain",scope_compact,0,0.,True)
    # Full law consolidation: no recursive history or prior root in steady state.
    # Warm starts from original base, not fictitious projected patch cores.
    for label,family,warm in (("full-cold","tt",None),("full-warm","tt",oldbank.base),("full-rule","rule",None),("full-memo","memo",None)):
        if warm is not None and warm.family!="tt":continue
        s,m=select(family,fx,fy,cx,cy,seed,warm=warm)
        if s is not None:put(label,s,m["work"],m["ms"])
        else:result[label]=dict(admitted=False,work=m["work"],ms=m["ms"],reason="no fit")
    passers=[k for k in laws if not k.endswith("scope-abstain")]
    partial=[k for k in laws if k.endswith("scope-abstain")]
    chosen=min(passers,key=lambda k:(result[k]["outside_exact"]!=result[k]["outside_n"],result[k]["work"],result[k]["heap"])) if passers else (min(partial,key=lambda k:result[k]["heap"])if partial else None)
    return laws,result,chosen
def walk(root):
    if root is not None:
        yield root
        yield from walk(root.left);yield from walk(root.right)

def rebind_bank(law,prior_root):
    """Scope-aware explicit re-admission after semantic-equivalent ABA.
    Changes receipt proof/spec identity; old capability never revives."""
    require(type(law)is TapeLaw and law.intact() and law.tape.current() and type(law.spec)is Bank,
            "qualified prior bank capability")
    root=law.tape.roots[0]
    require(sem(prior_root)==law.semantic and prov(prior_root)==law.provenance and sem(root)==law.semantic,
            "not exact semantic ABA")
    require(law.spec.check_receipts(prior_root),"prior domain proof mismatch")
    if law.current():return law
    data,groups=law.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
    new=law.spec.certify(root);pred=new.predict(cx);fit=new.predict(fx)
    require(np.array_equal(pred,law.spec.predict(cx),equal_nan=True),"ABA changed model output")
    finite=np.isfinite(pred);err=np.abs(pred[finite]-cy[finite])
    require(len(err)>0 and int(finite.sum())==law.cal_count and int(np.isfinite(fit).sum())==law.fit_count,"ABA changed coverage")
    for m in new.masks():
        selected=mask_array(m)[ids(cx)]&finite;e=np.abs(pred[selected]-cy[selected])
        require(not len(e) or (e.mean()<=CAL_MAE and e.max()<=CAL_MAX),"ABA domain calibration")
    support=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(len(SHAPE)))
    require(support==law.support,"ABA changed categorical support")
    return admit(law.tape,8,new,float(err.mean()),float(err.max()),law.fit_count,law.cal_count,groups,support)
