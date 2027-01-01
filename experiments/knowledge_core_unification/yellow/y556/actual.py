"""Actual source-qualified HKB 256/512 storage and detached multi-zone map.
Capacity/safety panels are declared illustrative; no native tick or physical
capacity evidence. Geometry lower bounds not actual time.
"""
import json,numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y556.map import choose,bind,inverse_numeric,bound

def run():
 out=[]
 for seed in (28341,28343,28347):
  w=world(seed+20000,12);mem={k:Memory.acquire(w.body,('sense',),width=k,seed=seed) for k in (256,512)}
  cases=[]
  for name in sorted(w.states):
   qs={k:QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient')) for k,m in mem.items()};h={k:q.packet.h() for k,q in qs.items()};diff=float(np.max(abs(h[256]-h[512])));same=np.array_equal(h[256]>0,h[512]>0);assert same and diff<1e-8
   r=dict(source=name,storage_pair_max_error=diff,same_support=same,panels=[])
   for caps,act in (((5,7,6),2),((4,7,6,5),3)):
    n=len(caps);gmap={}
    for safe in ((True,)*n,(False,)+(True,)*(n-1)):
     for width,q in qs.items():
      m=mem[width];v=q.packet.h();p=v>0;g=choose(p,caps,safe,active_cap=act)
      drive=bind(q,m,g);o=inverse_numeric(q,m,g,drive,drive>0);assert o['max_error']==0 and np.array_equal(o['values'],v) and not o['physical_authority']
      assert all(np.all(drive[z]==0) for z in range(n) if not safe[z])
      ids=tuple(map(int,np.flatnonzero(p.any(axis=1))));sizes=tuple(int(p[i].sum()) for i in ids);block=tuple(i*n//64 for i in ids)
      base=bound(block,sizes,caps,act) if all(safe[z] for z in block) else None
      if base is not None:assert g.lower_ticks<=base[0][0]
      r['panels'].append(dict(backing_width=width,control_safe=safe,capacity=caps,active_cap=act,lower_ticks=g.lower_ticks,total_events=g.total_events,block_lower=None if base is None else base[0][0],block_events=None if base is None else base[0][1],demand=g.demand,optimal=g.optimal,search_states=g.search_states,map_sha=g.identity,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,exact_numeric=o['max_error'],physical_authority=False))
      if width==256:gmap[safe]=g.identity
      else:assert gmap[safe]==g.identity
   cases.append(r)
  out.append(dict(seed=seed,cases=cases))
 return dict(scope='actual HKB factual recovery across backing widths; illustrative detached geometry controls; zero native ticks',owners=out)
if __name__=='__main__':print(json.dumps(run(),indent=2))
