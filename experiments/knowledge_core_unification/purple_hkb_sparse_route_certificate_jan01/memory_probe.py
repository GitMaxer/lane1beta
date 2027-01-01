"""One query peak Python-traced allocation, not total process RSS."""
import gc,json,tracemalloc
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.hkb.content_scalar import SearchGeometry
from fixture import fixture,route,cue_for
from adapter import Session
out=[]
for d in (256,512):
 for seed in (4301,4327,4337):
  w,m,seal=fixture(seed,48,d)
  geo=SearchGeometry(seal)
  rs=tuple(route(HOME,cue_for(w,k)) for k in sorted(w.states)[:4])
  s=Session(seal,w.body)
  for variant,kwargs in [('scalar',dict(reference_geometry=geo)),('shared',{}),('hybrid',dict(reference_geometry=geo,adaptive=True))]:
   gc.collect();tracemalloc.start()
   r=s.query(rs,max_pages=256,**kwargs)
   allocated,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
   out.append(dict(d=d,seed=seed,variant=variant,current=allocated,peak=peak,decoded=r.pages_decoded,hkb_allocation=m.allocation(),geometry_bytes=8*len(geo._bounds)))
print(json.dumps(out))
