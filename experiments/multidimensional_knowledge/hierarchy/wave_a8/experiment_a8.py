"""A8 compact dense + confidence-qualified sparse rare prototype hybrid."""
from __future__ import annotations
from dataclasses import dataclass
import argparse,math,json,sys,time,resource
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/"wave_a7"),str(root/"wave_a6"),str(root/"wave_a4"),str(root/"wave_a5")]
from experiment_a7 import (make_world,fit_generalized,group_threshold,unknown_eval,MODES)
from experiment_a6 import (S,FACETS,OLD,KNOWN,RARE,KEEP,KOLD,KNEW,local_stats,combine,grow_sensor,MEMORY_BUDGET)
from experiment_a4 import (IMBALANCES,PHASES,build_stats,add_stats,reggram,design,f1,guard)
from experiment_a5 import groups,calibration_groups
SEEDS=(307,311,313)
SCARCE_MAX=8
MIN_PREC=.50
MAX_UNKNOWN_EXTRAS=.05
MIN_CORRECT=4


def array_payload(arrays):
    return sum(a.nbytes for a in arrays)

def array_resident(arrays):
    # All stored numeric arrays own their buffers; includes Python ndarray
    # headers, not interpreter/allocator/system memory.
    return sum(sys.getsizeof(a)for a in arrays)


@dataclass(frozen=True)
class DenseHead:
    coeff:np.ndarray
    scale:np.ndarray|None=None
    def arrays(self):return (self.coeff,) if self.scale is None else (self.coeff,self.scale)
    def predict(self,x):
        if self.scale is not None:
            w=self.coeff.astype(np.float32)*self.scale[None,:]
            return design(x).astype(np.float32)@w
        z=design(x).astype(self.coeff.dtype)
        return z@self.coeff


@dataclass(frozen=True)
class Configured:
    head:object
    thresholds:np.ndarray
    seen:np.ndarray
    def arrays(self):
        if hasattr(self.head,"arrays"):a=self.head.arrays()
        else:
            h=self.head;a=(h.bank.a,h.indices,h.weights,h.offset,h.center,h.seen,h.counts,h.coarse)
        return a+(self.thresholds,self.seen)
    def scores(self,x):return self.head.predict(x)
    def predict(self,x):
        p=self.scores(x)>=self.thresholds;p[:,:S.leaves]&=self.seen[None,:];return p
    @property
    def bytes(self):return array_payload(self.arrays())
    @property
    def resident(self):return array_resident(self.arrays())+sys.getsizeof(self)+sys.getsizeof(self.head)


@dataclass(frozen=True)
class RareHead:
    axes:np.ndarray
    center:np.ndarray
    ids:np.ndarray
    indices:np.ndarray
    weights:np.ndarray
    offset:np.ndarray
    mean:np.ndarray
    std:np.ndarray
    def arrays(self):return (self.axes,self.center,self.ids,self.indices,self.weights,self.offset,self.mean,self.std)
    def raw(self,x):
        if not len(self.ids):return np.empty((len(x),0),dtype=np.float32)
        # Stable old and residual blocks, bounded rare-only coefficient matrix.
        q=x.astype(np.float32)
        z=np.concatenate((q@np.ascontiguousarray(self.axes[:,:KOLD]),q@np.ascontiguousarray(self.axes[:,KOLD:])),axis=1)-self.center
        w=np.zeros((len(self.ids),z.shape[1]),dtype=np.float32)
        np.put_along_axis(w,self.indices,self.weights,axis=1)
        return z@w.T+self.offset
    def score(self,x):return (self.raw(x).astype(np.float64)-self.mean)/self.std


@dataclass(frozen=True)
class Hybrid:
    base:Configured
    rare:RareHead
    cut:np.ndarray  # length one, payload counted; inf means no activation
    def arrays(self):return self.base.arrays()+self.rare.arrays()+(self.cut,)
    @property
    def bytes(self):return array_payload(self.arrays())
    @property
    def resident(self):return array_resident(self.arrays())+sys.getsizeof(self)+sys.getsizeof(self.base)+sys.getsizeof(self.base.head)+sys.getsizeof(self.rare)
    def predict(self,x):
        p=self.base.predict(x)
        if len(self.rare.ids) and np.isfinite(self.cut[0]):p[:,self.rare.ids]|=self.rare.score(x)>=self.cut[0]
        return p


def quantized_int16(w):
    scale=np.maximum(np.abs(w).max(0),1e-12)/32767.
    q=np.clip(np.rint(w/scale),-32767,32767).astype(np.int16)
    return DenseHead(q,scale.astype(np.float32))


def configure(head,vx,vy,seen):
    t=np.array(group_threshold(head.predict(vx),vy,seen),dtype=np.float64,copy=True)
    return Configured(head,t,np.array(seen,dtype=bool,copy=True))


def select_scarce(counts,budget_base):
    # Fixed exact array budget, reserve 16KiB for object/metadata overhead.
    axis_bytes=S.p*(KOLD+KNEW)*4+(KOLD+KNEW)*4
    per=KEEP*(4+4)+4+4+8+8
    limit=max(0,(MEMORY_BUDGET-budget_base-axis_bytes-8-16384)//per)
    ids=np.flatnonzero((counts[:S.leaves]>0)&(counts[:S.leaves]<=SCARCE_MAX))
    order=np.lexsort((ids,counts[ids]));return ids[order[:limit]].astype(np.int32)


def fit_rare(bank,st,old_y,new_y,ids,xt,yt,xa,ya):
    a=bank.a;k=a.shape[1];center=st.total@a/st.n
    zz=a.T@st.xx@a/st.n-np.outer(center,center)
    idx=np.zeros((len(ids),KEEP),dtype=np.int32);wout=np.zeros((len(ids),KEEP),dtype=np.float32);offset=np.zeros(len(ids),dtype=np.float32)
    lookup={int(label):j for j,label in enumerate(ids)}
    for facet in groups()[:-1]:
        selected=np.array([i for i in facet if int(i)in lookup],dtype=int)
        if not len(selected):continue
        pos=np.array([lookup[int(i)]for i in selected]);rel=np.array([int(i-facet[0])for i in selected])
        weights=st.count[facet];p=weights/st.n;std=np.sqrt(np.maximum(p*(1-p),1/st.n))
        yy=np.zeros((len(facet),len(facet)))
        for labels in (old_y,new_y):
            for i in range(0,len(labels),256):
                t=labels[i:i+256][:,facet].astype(float);yy+=t.T@t
        yy=yy/st.n-np.outer(p,p)
        zy=(st.raw_sum[facet]@a).T/st.n-center[:,None]*p
        standardized=yy/std[:,None]/std[None,:];standardized.flat[::len(std)+1]+=.05
        scaled=zy/std[None,:];joint=np.linalg.solve(standardized,scaled.T)
        residual=zz-scaled@joint;residual=(residual+residual.T)*.5
        residual.flat[::k+1]+=.10*float(np.trace(residual))/k+.005
        effect=(joint/std[:,None])[rel]*(weights[rel]/(weights[rel]+2))[:,None]
        raw=np.linalg.solve(residual,effect.T).T
        chosen=np.argsort(-np.abs(raw),axis=1,kind="stable")[:,:KEEP];v=np.take_along_axis(raw,chosen,axis=1)
        idx[pos]=chosen;wout[pos]=v;offset[pos]=-.5*(np.take_along_axis(effect,chosen,axis=1)*v).sum(1)
    rare=RareHead(a.astype(np.float32),center.astype(np.float32),ids.copy(),idx,wout,offset,np.zeros(len(ids)),np.ones(len(ids)))
    # Observed TRAIN negative reference, per class. No test or unknown labels.
    count=np.zeros(len(ids));total=np.zeros(len(ids));sq=np.zeros(len(ids))
    for x,y in ((xt,yt),(xa,ya)):
        for i in range(0,len(x),256):
            z=rare.raw(x[i:i+256]).astype(float);negative=~y[i:i+256][:,ids]
            count+=negative.sum(0);total+=(z*negative).sum(0);sq+=(z*z*negative).sum(0)
    mean=total/np.maximum(count,1);std=np.sqrt(np.maximum(sq/np.maximum(count,1)-mean*mean,1e-8))
    return RareHead(rare.axes,rare.center,rare.ids,rare.indices,rare.weights,rare.offset,mean,std)


def calibrate_overlay(base_pred,rare_score,y,ids,seen):
    if not len(ids):return np.inf,{"enabled":False,"reason":"no_scarce_support"}
    candidate=np.r_[2.,3.,4.,5.,6.,8.,np.quantile(rare_score,[.85,.9,.95,.975,.99,.995,.999,.9995,.9999])]
    gt=y[:,ids];base=base_pred[:,ids]
    unknown_mask=np.zeros_like(gt);unknown_only_count=0
    for facet in groups()[:-1]:
        unknown=y[:,facet[~seen[facet]]].any(1);known=y[:,facet[seen[facet]]].any(1);only=unknown&~known
        pos=np.flatnonzero(np.isin(ids,facet))
        if len(pos):unknown_mask[:,pos]=only[:,None]
        unknown_only_count+=int(only.sum())
    best=None;rows=[]
    for t in sorted(set(map(float,candidate))):
        add=(rare_score>=t)&~base
        correct=int((add&gt).sum());false=int((add&~gt).sum());prec=correct/max(1,correct+false)
        unknown_extra=int((add&unknown_mask).sum())/max(1,unknown_only_count)
        f=f1(base|add,gt)["micro"]
        ok=correct>=MIN_CORRECT and prec>=MIN_PREC and unknown_extra<=MAX_UNKNOWN_EXTRAS
        r={"threshold":t,"correct":correct,"false":false,"precision":prec,"unknown_extra_per_facet":unknown_extra,
           "rare_micro":f,"eligible":ok};rows.append(r)
        if ok and (best is None or (f,t)>(best["rare_micro"],best["threshold"])):best=r
    if best is None:return np.inf,{"enabled":False,"reason":"insufficient_validation_precision_or_unknown_safety","candidates":rows}
    return best["threshold"],{"enabled":True,"selected":best,"base_rare_micro":f1(base,gt)["micro"],"candidates":rows}


def eval_one(name,model,rows,seen,rare_ids,new_ids,scarce,base=None):
    out={}
    for k in ("old_test","old_shift","new_test","high_order","rare_test","unknown_test"):
        x,y,_=rows[k];model.predict(x);elapsed=[]
        for _ in range(3):start=time.perf_counter();p=model.predict(x);elapsed.append(time.perf_counter()-start)
        u=unknown_eval(p,y,seen)
        r={"leaf":f1(p[:,:S.leaves],y[:,:S.leaves]),"rare":f1(p[:,rare_ids],y[:,rare_ids]),
            "scarce":f1(p[:,scarce],y[:,scarce]) if len(scarce)else None,
            "new_leaf":f1(p[:,new_ids],y[:,new_ids]),"coarse":f1(p[:,S.leaves:],y[:,S.leaves:]),"full":f1(p,y),
            "coverage":float(p[:,:S.leaves].any(1).mean()),"unknown":u,"median_predict_ms":float(np.median(elapsed))*1e3,"rows":len(x)}
        if base is not None:
            b=base.predict(x);other=np.ones(S.labels,dtype=bool);other[scarce]=False
            additions=p&~b;r.update(common_exact=bool(np.array_equal(p[:,other],b[:,other])),
                removed=int((b&~p).sum()),added_true=int((additions&y).sum()),added_false=int((additions&~y).sum()))
        out[k]=r
    return {"name":name,"numeric_inference_bytes":model.bytes,"resident_array_header_estimate":model.resident,"eval":out}


def run(seed,mode,imbalance,phase):
    rows=make_world(seed,mode,imbalance,phase);xt,yt,_=rows["old_train"];xa,ya,_=rows["new_train"]
    counts=yt.sum(0)+ya.sum(0);seen=counts[:S.leaves]>0
    rare_ids=np.array([i for i in range(S.leaves)if i%S.levels in RARE]);new_ids=np.array([i for i in range(S.leaves)if OLD<=i%S.levels<KNOWN])
    if not np.all(counts[rare_ids]==4)or np.any(counts[:S.leaves][np.array([i%S.levels>=KNOWN for i in range(S.leaves)])]):
        raise AssertionError("fixed rare/unknown dose")
    vx=np.concatenate((rows["old_val"][0],rows["new_val"][0],rows["unknown_val"][0]));vy=np.concatenate((rows["old_val"][1],rows["new_val"][1],rows["unknown_val"][1]))
    t0=time.perf_counter();old_aff=build_stats((xt,yt));aff=add_stats(old_aff,build_stats((xa,ya)));stats_ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();w=np.linalg.solve(reggram(aff),aff[1]);dense_ms=(time.perf_counter()-t0)*1e3
    d64=configure(DenseHead(w),vx,vy,seen);d32=configure(DenseHead(w.astype(np.float32)),vx,vy,seen)
    d16=configure(quantized_int16(w),vx,vy,seen)
    ids=select_scarce(counts,d32.bytes)
    t0=time.perf_counter();old=local_stats(xt,yt);new=local_stats(xa,ya);combined=combine(old,new);oldb,bank=grow_sensor(old,new)
    rare=fit_rare(bank,combined,yt,ya,ids,xt,yt,xa,ya);rare_ms=(time.perf_counter()-t0)*1e3
    cut,cal=calibrate_overlay(d32.predict(vx),rare.score(vx),vy,ids,seen)
    hybrid=Hybrid(d32,rare,np.array([cut],dtype=np.float64))
    if hybrid.bytes>MEMORY_BUDGET or hybrid.resident>MEMORY_BUDGET:raise AssertionError("hybrid inference cap")
    t0=time.perf_counter();proto=configure(fit_generalized(bank,combined,aff,yt,ya,conditional=True),vx,vy,seen);pms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();naive=configure(fit_generalized(bank,combined,aff,yt,ya,conditional=False),vx,vy,seen);nms=(time.perf_counter()-t0)*1e3
    result=[]
    for n,m,ms in (("dense64",d64,dense_ms),("dense32",d32,dense_ms),("dense_int16",d16,dense_ms),
        ("prototype",proto,pms),("naive",naive,nms),("hybrid",hybrid,dense_ms+rare_ms)):
        if n!="dense64" and m.bytes>MEMORY_BUDGET:raise RuntimeError("numeric cap")
        o=eval_one(n,m,rows,seen,rare_ids,new_ids,ids,d32 if n=="hybrid"else None);o["fit_ms"]=ms;result.append(o)
        guard()
    x=rows["high_order"][0];s64=d64.scores(x);s32=d32.scores(x);s16=d16.scores(x)
    return {"seed":seed,"mode":mode,"imbalance":imbalance,"phase":phase,"scarce_count":len(ids),"designated_rare_selected":int(np.isin(rare_ids,ids).sum()),
            "overlay":cal,"models":result,"compression":{"fp32_score_max_error":float(np.max(np.abs(s64-s32))),
              "int16_score_max_error":float(np.max(np.abs(s64-s16))),"fp32_decision_equal_fraction":float((d64.predict(x)==d32.predict(x)).mean()),
              "int16_decision_equal_fraction":float((d64.predict(x)==d16.predict(x)).mean())},
            "old_axis_prefix_exact":bool(np.array_equal(oldb.encode(rows["old_test"][0]),bank.encode(rows["old_test"][0])[:,:KOLD])),
            "common_stats_ms":stats_ms,"local_stats_bytes":old.bytes+new.bytes,"affine_stats_bytes":aff[0].nbytes+aff[1].nbytes,
            "peakRSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter();r=[]
    for phase in PHASES:
        for imbalance in IMBALANCES:
            for mode in MODES:
                for seed in SEEDS:
                    out=run(seed,mode,imbalance,phase);r.append(out);print(phase,imbalance,mode,seed,"done",out["peakRSS_KiB"],flush=True)
    a.out.write_text(json.dumps({"protocol":"hierarchy-waveA8","rows":r,"wall_s":time.perf_counter()-start},indent=2,allow_nan=False))
if __name__=="__main__":main()
