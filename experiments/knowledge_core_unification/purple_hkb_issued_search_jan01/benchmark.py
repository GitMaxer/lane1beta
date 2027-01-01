"""Independent issued M query work (same actual source and page generation)."""
from time import perf_counter
from pathlib import Path
from statistics import median
from unittest.mock import patch
import json,tracemalloc
from .session import Session
from ..hkb.bound_world import world,report,HOME
from ..hkb.body import _receipt
from ..hkb.superposition import Memory,_probe
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route

CASES=((20411,24),(20417,48),(20429,72))
TYPES=('stock','hybrid','compact','flat')
def make(seed,n,kind):
 w=world(seed,n,reserved=('new-0','new-1'));o=w.body
 if kind=='stock':b=BodyInterface(Memory.acquire(o,('sense',),seed=seed,width=256),o)
 elif kind=='hybrid':b=BodyInterface(HybridMemory.acquire(o,('sense',),seed=seed,width=512),o)
 else:b=CompactGate(o,CodecPolicy(('sense',),seed,representation=kind,locality='context' if kind=='compact'else'direct',column_cache_budget=1<<20,decision_cache_budget=1<<19),1000000)
 return w,b

def requests(w,n,max_pages=64):
 forms=[]
 for i in (0,1,2,n//2,n-1):
  q=_probe((*HOME,'sense','agent','held-'+str(i),'patient'));f=factual(w.body,q).paired
  full=Route(HOME,'sense','agent','patient',f);part=Route(HOME,'sense','agent','patient',Field(f.rows[:2]));rev=Route(HOME,'sense','patient','agent',f);out=Route(('lab','south',7),'sense','agent','patient',f)
  for r in ((full,),(part,),(full,part,rev,out)):
   for top in (1,4,16):forms.append((r,dict(top_k=top,max_pages=max_pages)))
 return forms

def run(seed,n,kind,*,max_pages=64,session=Session):
 w,b=make(seed,n,kind);forms=requests(w,n,max_pages);data=[];prev=None
 for phase in ('initial','acquire','revision','revoke'):
  if phase=='acquire': b.write(tuple(Write(report('new-'+str(i),g,'new-'+str(i),w.states['held-'+str(i)]),None)for i in range(2)for g in ('red','blue')))
  if phase=='revision': b.write(tuple(Write(report('new-0',g,'new-0',w.states['held-2'],revision=1),0)for g in ('red','blue')))
  if phase=='revoke':b.write(tuple(Revoke(_receipt(w.body._active['new-1.'+g][0]))for g in ('red','blue')))
  if prev is not None:assert not prev.current()
  t=perf_counter();s=session(b);setup_ms=(perf_counter()-t)*1e3;prev=s
  old_times=[];new_times=[];source_reads=0;display_reads=0;scores=0;max_retained=0;fingerprints=[]
  path='experiments.knowledge_core_unification.'+('purple_hkb_public_interface_jan01.interface'if kind in ('stock','hybrid')else'purple_compact_sole_jan01.gate')+'.factual'
  for routes,p in forms:
   # Measure uninstrumented calls; count source calls separately once.
   t=perf_counter();base=b.propose(routes,**p);old_times.append((perf_counter()-t)*1e3);t=perf_counter();x,m=s.propose(routes,**p);new_times.append((perf_counter()-t)*1e3);assert x.wire()==base.wire()
   with patch(path,wraps=factual)as probe:assert b.propose(routes,**p).wire()==base.wire();source_reads+=probe.call_count
   display_reads+=m.displayed_source_reads;scores+=m.eligible_scores;max_retained=max(max_retained,m.retained_top_hits)
  # Separate per-query allocation peaks, tracemalloc Python/NumPy allocation
  # observations, not total process RSS. Same request, no retained old trace.
  r,p=forms[-3];peak=[]
  for call in (lambda:b.propose(r,**p),lambda:s.propose(r,**p)):
   tracemalloc.start();call();_,a=tracemalloc.get_traced_memory();tracemalloc.stop();peak.append(a)
  data.append(dict(phase=phase,requests=len(forms),exact=len(forms),source_reads_baseline=source_reads,source_reads_issued=display_reads,eligible_scores=scores,retained_top_max=max_retained,session_setup_ms=setup_ms,baseline_total_ms=sum(old_times),issued_total_ms=sum(new_times),baseline_median_ms=median(old_times),issued_median_ms=median(new_times),allocation_peak_baseline=peak[0],allocation_peak_issued=peak[1]))
 return dict(seed=seed,n=n,carrier=kind,rows=data)
if __name__=='__main__':
 out=[];p=Path(__file__).with_name('results.json')
 for seed,n in CASES:
  for kind in TYPES:
   x=run(seed,n,kind);out.append(x);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,n,kind,'requests',sum(r['exact']for r in x['rows']),flush=True)
