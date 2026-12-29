"""Integrated W20 fixed source and update panels."""
import json,time,resource
import numpy as np
from knowledge_store import *
from virtual_geometry import World
SEEDS=(10101,10103)
SCOPES=('source-A','source-B')
N=15000
def run(seed):
 st=Store(max_events=40000);r=np.random.default_rng(seed);worlds={s:World(seed+1000*i) for i,s in enumerate(SCOPES)}
 data={};t=time.perf_counter()
 for ns in SCOPES:
  x=r.integers(0,V,(N,A));y=worlds[ns].endpoint(x)[:,0,0];data[ns]=(x,y)
  for i in range(N):
   a=tuple((j,int(x[i,j])) for j in range(A) if i<896 or i>=1408 and (i+j)%5)
   # 384 law source facts; full / partial query source with no endpoint
   if 896<=i<1408:a=tuple((j,int(x[i,j]))for j in range(A) if j not in (0,2,4,5))
   f=(("relation",int(y[i])),) if i<384 else ()
   st.apply(Event(ns,f"e{i}",f"s{i}",-1,"append",a,f))
 build=time.perf_counter()-t
 # train on exact observed source, distinct scopes despite shared subject IDs.
 t=time.perf_counter();laws={ns:st.qualify(ns,"relation",0,[f"s{i}"for i in range(256)],[f"s{i}"for i in range(256,384)])for ns in SCOPES}
 fit=time.perf_counter()-t
 results={};t=time.perf_counter()
 for ns in SCOPES:
  x,y=data[ns];full=[st.query(ns,f"s{i}","relation")for i in range(384,896)]
  partial=[st.query(ns,f"s{i}","relation",True)for i in range(896,1408)]
  assert all(q.kind=='conditional_known_schema' and q.evidence_digest==laws[ns].digest for q in full)
  assert all(q.value==int(y[i]) for i,q in zip(range(384,896),full))
  assert all(q.value==int(y[i]) for i,q in zip(range(896,1408),partial) if q.value is not None)
  assert all(st.query(ns,f"s{i}","relation").kind=='unknown' for i in range(896,1408))
  results[ns]={"full_correct":len(full),"partial_correct":sum(q.value is not None for q in partial),"partial_refused":sum(q.value is None for q in partial),"model_bytes":laws[ns].model.bytes}
 query=time.perf_counter()-t
 # Actual 1,000 refinement and 200 correction operations on distinct nonlaw sources.
 t=time.perf_counter()
 for k in range(1000):
  ns=SCOPES[k%2];i=1408+k;old=st.latest[(ns,f"s{i}")];a=old.axes.index(UNKNOWN)
  st.apply(Event(ns,f"r{k}",f"s{i}",old.rev,"refine",((a,int(data[ns][0][i,a])),)))
 for k in range(200):
  ns=SCOPES[k%2];i=3000+k;old=st.latest[(ns,f"s{i}")];a=next(j for j,v in enumerate(old.axes)if v>=0)
  st.apply(Event(ns,f"c{k}",f"s{i}",old.rev,"correct",((a,(old.axes[a]+1)%V),),()))
 update=time.perf_counter()-t
 # Direct source facts vs model. Invalidate only source law with changed
 # dependent coordinates or endpoint; unrelated relation field is orthogonal.
 x,y=data[SCOPES[0]]
 s=st.latest[(SCOPES[0],"s0")];observed=st.query(SCOPES[0],"s0","relation")
 assert observed.kind=="observed"
 st.apply(Event(SCOPES[0],"other","s0",s.rev,"refine",(),(("unrelated",1),)))
 assert not laws[SCOPES[0]].stale
 s=st.latest[(SCOPES[0],"s0")];corrected=st.apply(Event(SCOPES[0],"corr","s0",s.rev,"correct",(),(("relation",(observed.value+1)%5),)))
 assert laws[SCOPES[0]].stale and not laws[SCOPES[1]].stale
 assert st.query(SCOPES[0],"s384","relation").kind=="unknown"
 assert st.query(SCOPES[1],"s384","relation").kind=="conditional_known_schema"
 assert st.history[(SCOPES[0],"s0",0)].facts==(("relation",observed.value),)
 # Explicit absent dimension never wildcard, direct endpoint absence explicit.
 s=st.latest[(SCOPES[0],"s1500")];a=next(j for j,v in enumerate(s.axes)if v>=0)
 st.apply(Event(SCOPES[0],"absence","s1500",s.rev,"correct",((a,ABSENT),),()))
 assert "s1500" in st.exact_lookup(SCOPES[0],((a,ABSENT),))
 s=st.latest[(SCOPES[0],"s1500")];st.apply(Event(SCOPES[0],"absent-fact","s1500",s.rev,"refine",(),(("relation",ABSENT),)))
 assert st.query(SCOPES[0],"s1500","relation",True).kind=="observed_absence"
 # Strict transaction controls, direct scoped event IDs can share string.
 s=st.latest[(SCOPES[1],"s1500")];e=Event(SCOPES[1],"retract","s1500",s.rev,"retract");z=st.apply(e)
 assert st.apply(e)==z
 n=len(st.events);snap=st.latest[(SCOPES[1],"s1500")]
 for bad in [Event(SCOPES[1],"retract","s1501",0,"retract"),Event(SCOPES[1],"stale","s1500",0,"refine",((0,1),)),Event(SCOPES[1],"cross","s1500",1,"append",((0,1),))]:
  try:st.apply(bad);raise AssertionError("accepted malformed")
  except ValueError:pass
  assert len(st.events)==n and st.latest[(SCOPES[1],"s1500")]==snap
 # Compare index to full scan same observed fields and active source state.
 idx=scan=0.;returned=0
 for i in range(200):
  ns=SCOPES[i%2];ax=r.choice(A,2,replace=False);f=tuple((int(a),int(r.integers(V)))for a in ax)
  a=time.perf_counter();got=st.exact_lookup(ns,f);idx+=time.perf_counter()-a
  a=time.perf_counter();ref=tuple(sorted(s.subject for s in st.latest.values() if s.scope==ns and s.active and all(s.axes[a]==v for a,v in f)));scan+=time.perf_counter()-a
  assert got==ref;returned+=len(got)
 # Exact budget refusal separate store.
 cap=Store(1);cap.apply(Event("c","e","s",-1,"append"))
 try:cap.apply(Event("c","f","t",-1,"append"));raise AssertionError("cap")
 except ValueError:pass
 return dict(seed=seed,records=len(st.latest),events=len(st.events),history=len(st.history),postings=sum(len(v)for v in st.post.values()),build_s=build,fit_s=fit,query_s=query,update_s=update,index_s=idx,scan_s=scan,index_exact=200,returned=returned,stale_models=1,atomic_controls=4,results=results,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 for seed in SEEDS:print(json.dumps(run(seed),separators=(',',':'),sort_keys=True),flush=True)
