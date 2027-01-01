"""Actual HKB stock and affine codecs from source; equal observed coefficients."""
import json,time
from types import SimpleNamespace
import numpy as np
from .carrier import Snapshot, equivalent
from .benchmark import fixture
from experiments.knowledge_core_unification.hkb.superposition import Slot,_build,_directory,values
from experiments.knowledge_core_unification.hkb.affine_capacity import _pack
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.hkb.lattice import Field

def addr(k):
    i,j,o=k
    return ("scope",f"context-{i}",0,f"pred-{j}","source",f"object-{o}","target")

def run(seed,entropy=False):
    shape,records=fixture(seed,entropy)
    start=time.perf_counter(); tt=Snapshot.build(shape,records,rank_cap=4,byte_cap=4096); build=time.perf_counter()-start
    result={"seed":seed,"entropy":entropy,"flat_coefficients_bytes":136*32,
            "tt_admitted":tt is not None, "tt_build_ms":build*1e3}
    # Strong low-order additive control: the first fixture is deliberately additive,
    # so TT must not be credited with discovering higher-order composition.
    x=np.zeros((len(records),1+sum(shape[:-1])))
    x[:,0]=1
    for row,(i,j,k) in enumerate(records):
        x[row,1+i]=1; x[row,1+shape[0]+j]=1
        x[row,1+shape[0]+shape[1]+k]=1
    y=np.array([v for p,v in records.values()])
    start=time.perf_counter(); coef=np.linalg.lstsq(x,y,rcond=None)[0]; fit=(time.perf_counter()-start)*1e3
    est=x@coef
    result.update(additive_payload=coef.nbytes, additive_correct=sum(equivalent(a.tolist(),b.tolist()) for a,b in zip(est,y)),
                  additive_build_ms=fit, additive_max_error=float(np.max(abs(est-y))))
    if tt:
        req=tuple((k,p) for k,(p,v) in records.items())
        start=time.perf_counter()
        answers=tt.read_many(req,0); duration=(time.perf_counter()-start)*1e3
        result.update(tt_core_bytes=tt.sizes()["cores"],tt_total_bytes=sum(tt.sizes().values()),
                      tt_batch_ms=duration,tt_correct=sum(st=="observed" and equivalent(v,t)
                          for (st,v),(_,t) in zip(answers,records.values(),strict=True)))
    items=[(Slot(addr(k),1,p),Field(((0,round(v[3]*63),tuple(v[:3])),))) for k,(p,v) in records.items()]
    truth={s.key:values(f) for s,f in items}
    owner=SimpleNamespace(_owner=SimpleNamespace(namespace="matched"))
    for d in (256,512):
        for codec in ("stock","affine_dense"):
            start=time.perf_counter()
            pages=_build(items,d,seed,{}) if codec=="stock" else _pack(items,d,seed,"dense",{})
            build=(time.perf_counter()-start)*1000
            start=time.perf_counter()
            recovered={}
            for page in pages:
                rows=page.unbind(seed) if codec=="stock" else page.decode(seed)
                assert rows is not None
                recovered.update(rows)
            elapsed=(time.perf_counter()-start)*1000
            payload=sum(len(p.signal if codec=="stock" else p.payload) for p in pages)
            directory=len(_directory(owner,tuple(f"pred-{j}" for j in range(6)),d,seed,pages))
            # Directory contains same typed address, mask, pin; no value cache.
            result[f"{codec}_{d}"]={"pages":len(pages),"payload":payload,"directory":directory,
                                   "correct":sum(equivalent(values(f).tolist(),truth[k].tolist()) for k,f in recovered.items()),
                                   "batch_ms":elapsed, "build_ms":build}
    return result

if __name__=="__main__":
    print(json.dumps([run(s,e) for s in (260101,260103,260107,260109) for e in (False,"interaction",True)],indent=2))
