"""Independent exact compact life cycle checkpoint controls."""
from time import perf_counter
from pathlib import Path
import json
from .checkpoint import capture,restore
from ..hkb.bound_world import world,report,HOME
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_hkb_unified_carrier_jan01 import bridge
CASES=((20333,24,'compact'),(20339,48,'compact'),(20347,24,'flat'),(20353,48,'flat'))
def key(k):return (*HOME,'sense','agent',k,'patient')
def run(seed,n,rep):
 w=world(seed,n,reserved=('new-0','new-1'));p=CodecPolicy(('sense',),seed,representation=rep,locality='context'if rep=='compact'else'direct',column_cache_budget=1<<20,decision_cache_budget=1<<19);b=CompactGate(w.body,p,1000000);rows=[]
 for phase in ('initial','acquire','revision','revoke'):
  if phase=='acquire': b.write(tuple(Write(report('new-'+str(i),g,'new-'+str(i),w.states['held-'+str(i)]),None)for i in range(2)for g in ('red','blue')))
  if phase=='revision': b.write(tuple(Write(report('new-0',g,'new-0',w.states['held-2'],revision=1),0)for g in ('red','blue')))
  if phase=='revoke':b.write(tuple(Revoke(_receipt(w.body._active['new-1.'+g][0]))for g in ('red','blue')))
  qs=[_probe(key(k)).wire()for k in tuple('held-'+str(i)for i in range(n))+('new-0','new-1')];rr=tuple(Route(HOME,'sense','agent','patient',factual(w.body,_probe(key('held-'+str(i)))).paired)for i in range(3));old=[b.read(q)for q in qs];prop=bridge.issue_proposal(b,rr)
  t=perf_counter();cp=capture(b);capture_ms=(perf_counter()-t)*1e3;t=perf_counter();c=restore(cp.raw,expected_sha256=cp.sha256);exact_ms=(perf_counter()-t)*1e3;t=perf_counter();cold=CompactGate(KnowledgeBody.loads(b.owner.dumps()),p,b.combined_budget);cold_ms=(perf_counter()-t)*1e3
  assert [c.read(q)for q in qs]==old and bridge.receive_proposal(prop,c,rr).canonical==prop and capture(c).raw==cp.raw
  cold_reads=[cold.read(q)for q in qs];assert [a.factual for a in cold_reads]==[a.factual for a in old] and cold._state()[0::2]==b._state()[0::2]
  rows.append(dict(phase=phase,read_count=len(qs),exact_frames=len(qs),exact_proposal=1,cold_generation_equal=cold._state()[1]==b._state()[1],cold_frame_exact=sum(a==z for a,z in zip(cold_reads,old)),capture_ms=capture_ms,exact_restore_ms=exact_ms,cold_restore_ms=cold_ms,checkpoint_bytes=len(cp.raw),journal_bytes=len(b.owner.dumps()),m_wire=b.issued.memory.allocation()['total'],checkpoint_sha256=cp.sha256))
 return dict(seed=seed,n=n,rep=rep,rows=rows)
if __name__=='__main__':
 out=[run(*a)for a in CASES];Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2)+'\n');print('exact frames',sum(r['exact_frames']for x in out for r in x['rows']),'exact proposals',sum(r['exact_proposal']for x in out for r in x['rows']))
