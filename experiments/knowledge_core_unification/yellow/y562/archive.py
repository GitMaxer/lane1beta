"""Archived actual Y558 prefix replay, residual geometry only, zero added ticks."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y558.audit import audit,tree
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,remaining,validate,finish
from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual
from experiments.knowledge_core_unification.yellow.y485.online import digest
def review(path):
 a=audit(path);doc=json.loads(path.read_bytes());seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);tt=[tree(t) for t in doc['trees']];caps=tuple(doc['capacities'])
 out=dict(seed=seed,archive_sha=a['raw_sha'],sources=[],added_native_ticks=0)
 for s in doc['sources']:
  name=s['source'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));g=choose(q.packet.h()>0,caps,(True,)*4,active_cap=2);cs,p=build(q,m,g,tt)
  assert digest(p.identity)==digest(s['plan']['identity'])
  v=s['arms']['correct'];l=begin(q,m,v['start'][0],p.budget,p.scale)
  rows=[r['receipt'] for r in v['records']]
  full=append_epoch(q,m,l,g,p,rows);f=finish(q,m,full)
  assert f['max_error']==v['field']['max_error'] and len(rows)==f['ticks']
  row=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,exact_full_archive=True,committed=len(rows),full_error=f['max_error'],prefixes=[])
  out['sources'].append(row)
  for n in range(1,len(rows)):
   partial=append_epoch(q,m,l,g,p,rows[:n]);values,seen=validate(q,m,partial)
   assert not np.array_equal(seen,q.packet.h()>0)
   pending=np.flatnonzero(((q.packet.h()>0)&~seen).any(axis=1));blocked=tuple(sorted({g.facet_zone[i] for i in pending}))
   for z in blocked:
    r=remaining(q,m,partial,caps,tuple(i!=z for i in range(4)))
    rr=dict(prefix_ticks=n,blocked_zone=z,seen=int(seen.sum()),residual=int((q.packet.h()>0).sum()-seen.sum()),spent=partial.spent,status=r['status'])
    if r['status']=='mapped_residual':
     gg=r['geometry'];assert gg.demand[z]==0
     try:cc,pp=build_residual(q,m,partial,gg,tt)
     except ValueError as ex:rr.update(status='remaining_dose_refusal',reason=str(ex))
     else:
      assert pp.scale==p.scale and F(*pp.budget)+F(*partial.spent)==F(*l.budget)
      rr.update(status='detached_residual_feasible',new_map=gg.identity,lower_ticks=gg.lower_ticks,residual_mass=pp.nominal,remaining_budget=pp.budget)
    assert np.array_equal(validate(q,m,partial)[0],values)
    row['prefixes'].append(rr)
 return out
if __name__=='__main__':print(json.dumps([review(Path(p)) for p in sys.argv[1:]],indent=2))
