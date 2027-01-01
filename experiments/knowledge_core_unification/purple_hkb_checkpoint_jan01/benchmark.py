"""Locked small independent synthetic source-world replay; no native/GPU."""
from time import perf_counter
from hashlib import sha256
from pathlib import Path
import json
from .checkpoint import capture,restore
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import world,report,HOME
from ..hkb.superposition import Memory,_probe
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.budget_pages import BudgetMemory
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from ..hkb.joint import factual
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route

CASES=((20053,24,'stock',256),(20063,48,'stock',512),(20071,24,'hybrid',256),(20089,48,'hybrid',512),(20097,24,'budget',None),(20107,48,'budget',None))
def build(o,typ,width,seed):
 if typ=='stock':return Memory.acquire(o,('sense',),width=width,seed=seed)
 if typ=='hybrid':return HybridMemory.acquire(o,('sense',),width=width,seed=seed)
 return BudgetMemory.acquire(o,('sense',),budget=200000,seed=seed,optimize='memory')
def q(who):return _probe((*HOME,'sense','agent',who,'patient')).wire()
def scope(seed,n,typ,width):
 w=world(seed,n,reserved=('new-0','new-1'));b=BodyInterface(build(w.body,typ,width,seed),w.body)
 qids=tuple('held-'+str(i) for i in range(n))+('new-0','new-1');rows=[]
 for phase in ('initial','acquire','revise','revoke'):
  if phase=='acquire': b.write(tuple(Write(report('new-'+str(i),g,'new-'+str(i),w.states['held-'+str(i)]),None) for i in range(2) for g in ('red','blue')))
  if phase=='revise': b.write(tuple(Write(report('new-0',g,'new-0',w.states['held-2'],revision=1),0) for g in ('red','blue')))
  if phase=='revoke':b.write(tuple(Revoke(_receipt(w.body._active['new-1.'+g][0])) for g in ('red','blue')))
  calls=tuple(q(k) for k in qids);frames=[b.read(x) for x in calls];routes=tuple(Route(HOME,'sense','agent','patient',factual(w.body,_probe((*HOME,'sense','agent',k,'patient'))).paired) for k in ('held-0','held-1','held-2'))
  prop=b.propose(routes);t=perf_counter();cp=capture(b);capture_ms=(perf_counter()-t)*1e3;t=perf_counter();c=restore(cp.raw,expected_sha256=cp.sha256);exact_ms=(perf_counter()-t)*1e3
  journal=w.body.dumps();t=perf_counter();owner=KnowledgeBody.loads(journal);cold=BodyInterface(build(owner,typ,width,seed),owner);cold_ms=(perf_counter()-t)*1e3
  exact=[c.read(x) for x in calls];coldf=[cold.read(x) for x in calls];assert exact==frames and c.propose(routes)==prop and capture(c).raw==cp.raw
  assert [f.factual for f in coldf]==[f.factual for f in frames] and cold._state()[0::2]==b._state()[0::2]
  cold_geom=[(f.geometry['status'],f.geometry['levels']) for f in coldf];assert cold_geom==[(f.geometry['status'],f.geometry['levels']) for f in frames]
  rows.append(dict(phase=phase,read_count=len(calls),read_exact=len(exact),proposal_exact=True,source_partition_equal=cold._state()[0::2]==b._state()[0::2],cold_generation_equal=cold._state()[1]==b._state()[1],cold_wire_equal=sum(a==z for a,z in zip(coldf,frames)),checkpoint_bytes=len(cp.raw),journal_bytes=len(journal),capture_ms=capture_ms,exact_restore_ms=exact_ms,cold_restore_ms=cold_ms,checkpoint_sha256=cp.sha256))
 return dict(seed=seed,n=n,codec=typ,width=width,rows=rows)
if __name__=='__main__':
 out=[scope(*a) for a in CASES];Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2)+'\n');print('worlds',len(out),'phases',sum(len(x['rows']) for x in out),'exact reads',sum(p['read_exact'] for x in out for p in x['rows']),'cold generations equal',sum(p['cold_generation_equal'] for x in out for p in x['rows']))
