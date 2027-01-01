"""Generate source-disjoint HKB cue panels only for explicitly selected split."""
import time,json
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.hkb.content_bound import bounded_search
from experiments.knowledge_core_unification.hkb.content_scalar import SearchGeometry
from fixture import make,ROLES
SPLITS={"train":(55001,55003,55007),"cal":(55101,55103,55109),"held":(55201,55207,55211)}
def collect(split):
 rows=[];builds=[]
 for seed in SPLITS[split]:
  for w in (256,512):
   t=time.perf_counter_ns();body,m,seal,banks,samples,*_=make(seed,split,w);build_ns=time.perf_counter_ns()-t
   t=time.perf_counter_ns();geo=SearchGeometry(seal);geo_ns=time.perf_counter_ns()-t
   builds.append(dict(split=split,seed=seed,width=w,build_ns=build_ns,geo_ns=geo_ns,allocation=m.allocation(),banks=sum(len(b.storage) for b in banks.values())))
   for index,(place,role,mode,cue,truth) in enumerate(samples):
    bank=banks[place,role];other=ROLES[1] if role==ROLES[0] else ROLES[0]
    t=time.perf_counter_ns();base=bounded_search(seal,place,"sense",role,other,cue,geometry=geo,top_k=16).result;bns=time.perf_counter_ns()-t
    feats={};times={}
    for method in ("scalar","robust","recurrent"):
     t=time.perf_counter_ns();f=bank.score(cue,method);times[method]=time.perf_counter_ns()-t;feats[method]=asdict(f)
    exact=feats["scalar"]
    if exact["status"]=="scored":
      assert len(exact["ranked"])==base.eligible
      assert [x[0] for x in exact["ranked"][:16]]==[x.address for x in base.hits]
      assert np.allclose([x[1] for x in exact["ranked"][:16]],[x.distance for x in base.hits],rtol=0,atol=1e-10)
    else:assert base.status in ("unknown","unknown_cue","unknown_schema")
    assert not base.execution_permitted
    rows.append(dict(split=split,seed=seed,width=w,index=index,place=place,role=role,mode=mode,truth=truth,
                       baseline=base.status,baseline_candidate=base.candidate,baseline_ns=bns,
                       features=feats,feature_ns=times,eligible=base.eligible))
   print(split,seed,w,len(samples),"PASS",flush=True)
 return dict(rows=rows,builds=builds)
