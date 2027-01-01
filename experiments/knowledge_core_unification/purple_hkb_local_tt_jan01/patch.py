"""Fit-only detected conditional domain, local TT core/residual correction.

Independent calibration separately gates changed and protected domains.
Outside a local patch the immutable baseline Spec is executed bit-exactly.
No observed target fact is written or replaced by a hypothesis.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from time import perf_counter
import itertools,numpy as np
from ..hkb.contract import encode,require
from ..purple_hkb_deep_law_jan01.models import (
    SHAPE,CENTER,CAL_MAE,CAL_MAX,BYTE_CAP,WORK_CAP,select,solve,tt_forward,
)
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_hkb_fast_tape_jan01.law import admit,TapeLaw
from ..purple_hkb_fast_tape_jan01.tape import leaves,sem,prov
from ..purple_hkb_deep_law_jan01.histories import FEATURES
RETENTION=1e-6
@dataclass(frozen=True,slots=True)
class Block:
    # Each constraint is actual observed categorical axis + allowed values.
    constraints:tuple
    def mask(self,x):
        x=np.asarray(x);out=np.ones(len(x),dtype=bool)
        for i,levels in self.constraints:out&=np.isin(x[:,i],levels)
        return out
    def contains(self,cell):return all(cell[i] in values for i,values in self.constraints)
    def levels(self):
        c=dict(self.constraints);return tuple(c.get(i,tuple(range(n)))for i,n in enumerate(SHAPE))
    def reduce(self,x):
        out=[]
        for i,levels in enumerate(self.levels()):
            if len(levels)>1:
                mapping={v:j for j,v in enumerate(levels)}
                out.append(np.asarray([mapping[v]for v in x[:,i]],dtype=int))
        return np.column_stack(out)if out else np.empty((len(x),0),dtype=int)
    def shape(self):return tuple(len(v)for v in self.levels()if len(v)>1)

def infer_block(old_x,old_y,new_x,new_y):
    """No cal/held inputs. Infer smallest ≤2-axis domain from changed fit cells."""
    prior={tuple(x):float(y)for x,y in zip(old_x,old_y,strict=True)}
    require(set(prior)=={tuple(x)for x in new_x},"drift domain requires existing fit cells")
    changed=np.array([abs(prior[tuple(x)]-y)>1e-8 for x,y in zip(new_x,new_y,strict=True)])
    require(changed.any(),"no semantic fit drift")
    options={}
    for m in (1,2):
        for axes in itertools.combinations(range(len(SHAPE)),m):
            constraints=tuple((i,tuple(map(int,np.unique(new_x[changed,i]))))for i in axes
                              if len(np.unique(new_x[changed,i]))<SHAPE[i])
            if not constraints:continue
            block=Block(constraints);mask=block.mask(new_x)
            require(np.all(mask[changed]),"inferred block coverage")
            score=(int((mask&~changed).sum()),int(np.prod([len(v)for v in block.levels()])),
                   len(constraints),constraints)
            options[constraints]=(score,block)
    require(bool(options),"no localized fit drift domain")
    score,block=min(options.values(),key=lambda x:x[0])
    return block,dict(changed_fit=int(changed.sum()),unchanged_inside=score[0],domain_volume=score[1])

@dataclass(frozen=True,slots=True)
class PatchSpec:
    kind:str
    base:object
    block:Block
    support:bytes
    axis:int=-1
    blob:bytes=b""
    residual:object=None
    memo_keys:bytes=b""
    memo_values:bytes=b""
    retention_proof:bytes=b""
    @property
    def family(self):return self.kind
    @property
    def rank(self):return self.base.rank if self.residual is None else self.residual.rank
    def packed(self):
        base=self.base.packed();res=b""if self.residual is None else self.residual.packed()
        return encode(["conditional-patch.v1",self.kind,self.block.constraints,self.support.hex(),self.axis,
                       len(base),len(self.blob),len(res),len(self.memo_keys),len(self.memo_values),self.retention_proof.hex()])+base+self.blob+res+self.memo_keys+self.memo_values
    def predict(self,x):
        x=np.asarray(x,dtype=int);out=self.base.predict(x);inside=self.block.mask(x)
        if not inside.any():return out
        allowed=inside.copy()
        for i,mask in enumerate(self.support):allowed&=((int(mask)>>x[:,i])&1).astype(bool)
        out[inside&~allowed]=np.nan
        if self.kind=="scope-abstain":out[inside]=np.nan
        elif self.kind=="slice":
            cores=self.base.arrays()
            c=cores[self.axis].copy()
            levels=[j for j in range(c.shape[1])if self.support[self.axis]&(1<<j)]
            patch=np.frombuffer(self.blob,dtype="<f8").reshape(len(levels),c.shape[0],c.shape[2])
            for j,v in zip(levels,patch):c[:,j,:]=v
            cores[self.axis]=c
            out[allowed]=CENTER+tt_forward(cores,x[allowed])
        elif self.kind.startswith("residual-"):
            r=self.residual.predict(self.block.reduce(x[allowed]))
            out[allowed]+=2*(r-CENTER)
        elif self.kind=="exact-memo":
            keys=np.frombuffer(self.memo_keys,dtype="<u1").reshape(-1,len(SHAPE));ys=np.frombuffer(self.memo_values,dtype="<f8")
            known={tuple(k):v for k,v in zip(keys,ys)}
            for i in np.flatnonzero(allowed):out[i]=known.get(tuple(x[i]),np.nan)
        else:raise ValueError("conditional patch kind")
        return out

@dataclass(frozen=True,slots=True)
class DirectPatchSpec:
    """Single constrained axis: no second retained base operator required."""
    patched:object
    block:Block
    retention_proof:bytes=b""
    @property
    def family(self):return "direct-slice"
    @property
    def rank(self):return self.patched.rank
    def predict(self,x):return self.patched.predict(x)
    def packed(self):return encode(["direct-slice.v1",self.block.constraints,self.retention_proof.hex()])+self.patched.packed()

def cal_gate(spec,base,block,x,y,*,scope=False):
    pred=spec.predict(x);old=base.predict(x);inside=block.mask(x);outside=~inside
    require(inside.sum()>=12 and outside.sum()>=24,"independent cal domain coverage")
    finite=np.isfinite(pred)&(pred>=0)&(pred<=1)
    def stats(mask):
        m=mask&finite
        if not m.any():return dict(n=int(mask.sum()),predicted=0,mae=None,max=None)
        e=np.abs(pred[m]-y[m]);return dict(n=int(mask.sum()),predicted=int(m.sum()),mae=float(e.mean()),max=float(e.max()))
    i=stats(inside);o=stats(outside)
    def passes(m):return m["predicted"]==m["n"] and m["mae"] is not None and m["mae"]<=CAL_MAE and m["max"]<=CAL_MAX
    outside_delta=float(np.max(np.abs(pred[outside]-old[outside])))if np.all(finite[outside])else None
    bitwise=int(np.count_nonzero(pred[outside]==old[outside]))
    cal_ok=passes(o)and((i["predicted"]==0 and np.all(np.isnan(pred[inside])))if scope else passes(i))
    retention=outside_delta is not None and outside_delta<=RETENTION
    admitted=bool(cal_ok and retention)
    return dict(inside=i,outside=o,outside_max_change=outside_delta,outside_exact=bitwise,cal_gate=bool(cal_ok),
                retention_gate=bool(retention),admitted=admitted)

def slice_fit(base,block,x,y,axis,support):
    cores=base.arrays();m=len(x);k=axis;l=np.ones((m,1));r=np.ones((m,1))
    for j in range(k):l=np.einsum("ma,amb->mb",l,cores[j][:,x[:,j],:])
    for j in range(len(cores)-1,k,-1):r=np.einsum("amb,mb->ma",cores[j][:,x[:,j],:],r)
    c=cores[k].copy();A=np.einsum("ma,mb->mab",l,r).reshape(m,-1)
    for j in np.unique(x[:,k]):
        mask=x[:,k]==j;c[:,j,:]=solve(A[mask],y[mask]-CENTER).reshape(c.shape[0],c.shape[2])
    levels=tuple(map(int,np.unique(x[:,axis])))
    if len(block.constraints)==1 and block.constraints[0]==(axis,levels):
        # Reuse unchanged core bytes; exactly one axis slice changes. No
        # duplicated base operator or prediction gate is needed.
        blobs=list(base.blobs);blobs[axis]=np.asarray(c,dtype="<f8").tobytes()
        return DirectPatchSpec(replace(base,blobs=tuple(blobs)),block),m*A.shape[1]**2
    blob=np.stack([c[:,j,:]for j in levels]).astype("<f8").tobytes()
    return PatchSpec("slice",base,block,support,axis,blob),m*A.shape[1]**2

def retention_proof(tape,old_law,block,prior_root):
    """Independently verify every protected old fit/cal sample receipt.

    Old immutable tree root is exactly the original admitted law's semantic
    and provenance root. Current outside-domain subset must match all
    old cells/alpha/partition/receipt digests, including calibration.
    """
    require(type(old_law)is TapeLaw and old_law.tape is tape and old_law.intact() and tape.current()
            and sem(prior_root)==old_law.semantic and prov(prior_root)==old_law.provenance,
            "foreign or forged retention baseline")
    fi=FEATURES.index(old_law.feature)
    def outside(root):
        return {c.cell:(c.part,c.alphas[fi].hex(),c.receipt_proof.hex())for c in leaves(root)
                if not block.contains(c.cell)}
    old=outside(prior_root);new=outside(tape.roots[fi])
    require(old==new,"unrelated fit/cal source proof changed outside domain")
    return sha256(encode(sorted(old.items()))).digest(),dict(fit=sum(v[0]=="fit"for v in old.values()),
                                                            cal=sum(v[0]=="validate"for v in old.values()))

def compare(tape,old_law,block,seed,prior_root):
    """Full cold/warm and local candidates; fit/cal only; equal caps."""
    proof,protected=retention_proof(tape,old_law,block,prior_root)
    data,groups=tape.arrays(old_law.feature);fx,fy=data["fit"];cx,cy=data["validate"]
    base=old_law.spec;inside=block.mask(fx);local_x=fx[inside];local_y=fy[inside]
    require(len(local_x)>=24,"insufficient changed-domain fit")
    support=bytes(sum(1<<int(v)for v in np.unique(local_x[:,i]))for i in range(len(SHAPE)))
    allsupport=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(len(SHAPE)))
    results={};laws={}
    def evaluate(label,spec,work,ms,*,scope=False,attempts=None):
        if type(spec)in (PatchSpec,DirectPatchSpec):spec=replace(spec,retention_proof=proof)
        metric=cal_gate(spec,base,block,cx,cy,scope=scope)
        metric.update(retention_proof=proof.hex(),protected_source_fit=protected["fit"],protected_source_cal=protected["cal"])
        metric.update(work=int(work),ms=ms,model_spec_heap=heap(spec),attempts=attempts)
        if work>WORK_CAP:metric["admitted"]=False;metric["budget_refused"]=True
        if metric["admitted"]:
            # Empirical calibration on the explicitly covered domain only.
            covered=~block.mask(cx) if scope else np.ones(len(cx),dtype=bool)
            fitcovered=~inside if scope else np.ones(len(fx),dtype=bool)
            err=np.abs(spec.predict(cx[covered])-cy[covered])
            try:
                law=admit(tape,old_law.feature,spec,float(err.mean()),float(err.max()),int(fitcovered.sum()),int(covered.sum()),groups,allsupport)
                laws[label]=law;metric.update(model_heap=heap(law,{id(tape)}),model_wire=len(law.packed())+64)
            except ValueError:metric["admitted"]=False;metric["budget_refused"]=True
        results[label]=metric
    for label,warm in (("full-cold",None),("full-warm",base)):
        spec,metric=select("tt",fx,fy,cx,cy,seed, warm=warm)
        if spec is not None:evaluate(label,spec,metric["work"],metric["ms"],attempts=metric["attempts"])
        else:results[label]=dict(admitted=False,reason="no fit",work=metric["work"],ms=metric["ms"])
    # Every possible single TT-core correction fits local cells only;
    # selection is solely independent changed/outside calibration.
    t=perf_counter();candidates=[];work=0
    for axis in range(len(SHAPE)):
        spec,cost=slice_fit(base,block,local_x,local_y,axis,support);work+=cost
        metric=cal_gate(spec,base,block,cx,cy)
        candidates.append((not metric["admitted"],metric["inside"]["max"] if metric["inside"]["max"]is not None else float("inf"),
                           heap(spec),axis,spec,metric))
    winner=min(candidates,key=lambda v:(v[0],v[2]if not v[0]else v[1],v[1],v[3]))
    evaluate("local-slice",winner[4],work,(perf_counter()-t)*1000,
             attempts=[dict(axis=v[3],inside=v[5]["inside"],admitted=v[5]["admitted"])for v in candidates])
    # Residual fit on actual fit/cal cells inside block, scaled to [0,1].
    calinside=block.mask(cx);lx=block.reduce(local_x);lc=block.reduce(cx[calinside])
    y=.5+(local_y-base.predict(local_x))/2;cy2=.5+(cy[calinside]-base.predict(cx[calinside]))/2
    remaining=max(512,BYTE_CAP-heap(base)-800)
    for family in ("tt","rule","memo"):
        residual,metric=select(family,lx,y,lc,cy2,seed+17,shape=block.shape(),byte_cap=remaining,work_cap=WORK_CAP)
        label="local-residual-"+family
        if residual is not None:
            spec=PatchSpec("residual-"+family,base,block,support,residual=residual)
            evaluate(label,spec,metric["work"],metric["ms"],attempts=metric["attempts"])
        else:results[label]=dict(admitted=False,reason="no fit within remaining budget",work=metric["work"],ms=metric["ms"])
    # Exact local observed fit exceptions do not transfer to unseen cal cells.
    t=perf_counter();n=len(local_x)
    while n:
        spec=PatchSpec("exact-memo",base,block,support,memo_keys=np.asarray(local_x[:n],dtype="<u1").tobytes(),
                       memo_values=np.asarray(local_y[:n],dtype="<f8").tobytes())
        if heap(spec)+640<=BYTE_CAP:break
        n-=1
    evaluate("exact-memo",spec,0,(perf_counter()-t)*1000)
    scope=PatchSpec("scope-abstain",base,block,support)
    evaluate("scope-abstain",scope,0,0.,scope=True)
    full=[label for label in laws if label!="scope-abstain"]
    # Prefer exact retention, then measured deterministic work, then heap.
    if full:
        selected=min(full,key=lambda k:(results[k]["outside_exact"]!=results[k]["outside"]["n"],results[k]["work"],results[k]["model_heap"],results[k]["inside"]["mae"]))
    else:selected="scope-abstain" if "scope-abstain"in laws else None
    return laws,results,selected
