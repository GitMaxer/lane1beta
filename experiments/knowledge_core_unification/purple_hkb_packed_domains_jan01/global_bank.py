"""Packed global law: same strict source and calibration gates."""
from time import perf_counter
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_long_lifecycle_jan01.policy import (
 Bank,Edit,ALL,SHAPE,BITS,CAP,ROOT_CAP,TX_LAW_CAP,BYTE_CAP,WORK_CAP,CAL_MAE,CAL_MAX,
 fit_edit,proof,sem,prov,cover_bytes,except_mask,mask_array,levels,ids,select,TapeLaw,admit,heap,gate,repack)
from .packed import PackedBank,MAX_EDITS
def packed_candidates(tape,old,block,prior_root,seed):
    require(type(old)is TapeLaw and old.tape is tape and old.intact() and tape.current() and sem(prior_root)==old.semantic and prov(prior_root)==old.provenance,"invalid baseline")
    root=tape.roots[0];chg=cover_bytes(block);out=except_mask(bytes([255])*BITS,chg)
    require(proof(prior_root,out)==proof(root,out),"outside source changed")
    oldbank=old.spec.bank() if type(old.spec)is PackedBank else (old.spec if type(old.spec)is Bank else Bank(old.spec,()).certify(prior_root))
    require(oldbank.check_receipts(prior_root),"old domain source proof mismatch")
    data,groups=tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"];inside=block.mask(fx);x=fx[inside];y=fy[inside]
    require(len(x)>0,"empty affected fit")
    result={};laws={}
    support=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(len(SHAPE)))
    seen=set();heap(tape,seen);oldroot_bytes=heap(prior_root,seen)
    require(oldroot_bytes<=ROOT_CAP,"bounded transactional prior root")
    def put(label,spec,work,ms,scope=False):
        pt=perf_counter()
        if type(spec)is Bank:
            spec=spec.certify(root)
            if len(spec.edits)<=MAX_EDITS:spec=PackedBank.from_bank(spec)
        elif type(spec)is PackedBank:spec=spec.certify(root)
        metric=gate(spec,old.spec,block,cx,cy,scope)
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
        # Exact retention extends beyond cal to all declared categorical
        # cells. Unobserved held truth is never consulted.
        om=~block.mask(ALL);a=old.spec.predict(ALL[om]);b=spec.predict(ALL[om])
        metric["domain_outside_exact"]=bool(np.array_equal(a,b,equal_nan=True))
        metric["domain_outside_cells"]=int(om.sum())
        metric["domain_outside_exact_count"]=int(np.count_nonzero((a==b)|(np.isnan(a)&np.isnan(b))))
        finite=np.isfinite(a)&np.isfinite(b)
        metric["domain_outside_max_delta"]=float(np.max(np.abs(a[finite]-b[finite])))if finite.any()else 0.
        metric["domain_outside_unknown_changed"]=int(np.count_nonzero(np.isfinite(a)!=np.isfinite(b)))
        if not all(m["gate"]for m in protected):metric["admitted"]=False
        if work>WORK_CAP or (type(spec)is Bank and len(spec.edits)>MAX_EDITS):
            metric.update(admitted=False,budget_refused=True)
        if metric["admitted"]:
            cv=spec.predict(cx);fv=spec.predict(fx);m=np.isfinite(cv);err=np.abs(cv[m]-cy[m])
            if not len(err):metric["admitted"]=False;result[label]=metric;return
            try:
                law=admit(tape,8,spec,float(err.mean()),float(err.max()),int(np.isfinite(fv).sum()),int(m.sum()),groups,support)
                joint=heap((old,law),{id(tape)})
                require(joint<=TX_LAW_CAP,"bounded transactional prior and candidate law")
                laws[label]=law;metric.update(heap=heap(law,{id(tape)}),wire=len(law.packed())+64,
                                               transaction_law_heap=joint,transaction_extra_heap=joint+oldroot_bytes,
                                               edit_count=spec.n if type(spec)is PackedBank else len(spec.edits)if type(spec)is Bank else 0)
            except ValueError:metric.update(admitted=False,budget_refused=True)
        metric["certification_and_cal_ms"]=(perf_counter()-pt)*1000
        result[label]=metric
    # Actual new evidence may confirm an existing operator without refit;
    # the old capability is still stale, source proof must be reissued.
    ps=old.spec.predict(x);valid=np.isfinite(ps);e=np.abs(ps[valid]-y[valid])
    if valid.all() and len(e)>=24 and e.mean()<=CAL_MAE and e.max()<=CAL_MAX:
        put("confirm-existing",old.spec,0,0.)
    t=perf_counter();choices=[];cost=0
    for axis in range(len(SHAPE)) if len(x)>=24 else ():
        try:e,w=fit_edit(oldbank.base,block,x,y,axis)
        except ValueError:continue
        cost+=w;b=Bank(oldbank.base,oldbank.edits+(e,));m=gate(b,old.spec,block,cx,cy)
        choices.append((not m["admitted"],m["inside"]["max"]if m["inside"]["max"] is not None else 100.,axis,b))
    if choices:
        # On equal scientific gate, prefer geometrically compactable
        # whole-axis edits, then exact calibration error. No held selection.
        compactable=[]
        for failed,err,ax,b in choices:
            c=repack(b)
            if c is not None:compactable.append((failed,err,ax,c))
        best=min(choices,key=lambda a:(a[0],a[2] not in {v[2]for v in compactable if not v[0]},heap(a[3]),a[1],a[2]))[3]
        put("flat-slice",best,cost,(perf_counter()-t)*1000)
        if compactable:
            c=min(compactable,key=lambda a:(a[0],heap(a[3]),a[1],a[2]))[3]
            put("exact-repack",c,cost,(perf_counter()-t)*1000)
    # Exact sparse coefficient lookup control, not an observed fact.
    # Fit addresses and calibration addresses are independently disjoint.
    t=perf_counter();items=np.zeros(len(x),dtype=[("key","<u2"),("value","<f8")])
    items["key"]=ids(x);items["value"]=y
    remaining=max(0,BYTE_CAP-heap(oldbank)-900);n=min(len(items),remaining//items.dtype.itemsize)
    put("local-exact-memo",Bank(oldbank.base,oldbank.edits+(Edit(levels(block),-2,items[:n].tobytes()),)),n,(perf_counter()-t)*1000)
    # Scope is explicit, never old stale hypothesis hiding under new edit.
    scope=Bank(oldbank.base,oldbank.edits+(Edit(levels(block),-1,b""),))
    put("scope-abstain",scope,0,0.,True)
    scope_compact=repack(scope)
    if scope_compact is not None:put("repack-scope-abstain",scope_compact,0,0.,True)
    # Full law consolidation: no recursive history or prior root in steady state.
    # Warm starts from original base, not fictitious projected patch cores.
    for label,family,warm in (("full-cold","tt",None),("full-warm","tt",oldbank.base),("full-rule","rule",None),("full-memo","memo",None)):
        if warm is not None and warm.family!="tt":continue
        s,m=select(family,fx,fy,cx,cy,seed,warm=warm)
        if s is not None:put(label,s,m["work"],m["ms"])
        else:result[label]=dict(admitted=False,work=m["work"],ms=m["ms"],reason="no fit")
    return laws,result
