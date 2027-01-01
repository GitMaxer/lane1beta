"""Fresh matched issue -> canonical serialize -> compact wire -> independent
trusted receiver replay. No native/source mutations by proposal frames."""
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from statistics import median
import json,tracemalloc
from .bridge import Endpoint,pack_snapshot
from ..purple_hkb_unified_carrier_jan01 import bridge as ref
from ..purple_hkb_issued_search_jan01.benchmark import make,requests,TYPES
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..hkb.bound_world import report
from ..hkb.body import _receipt
from ..hkb.joint import factual
CASES=((20521,24),(20527,48),(20533,72));SELECT=(0,1,2,6,9,10,14,18,19,20,24,27,30,31,36,39,42,44)
def run(seed,n,kind):
 w,b=make(seed,n,kind);forms=[requests(w,n,256)[i]for i in SELECT];out=[]
 ref_path='experiments.knowledge_core_unification.'+('purple_hkb_public_interface_jan01.interface'if kind in ('stock','hybrid')else'purple_compact_sole_jan01.gate')+'.factual';fast_path='experiments.knowledge_core_unification.purple_hkb_issued_search_jan01.session.factual'
 for phase in ('initial','acquire','revision','revoke'):
  if phase=='acquire': b.write(tuple(Write(report('new-'+str(i),g,'new-'+str(i),w.states['held-'+str(i)]),None)for i in range(2)for g in ('red','blue')))
  if phase=='revision': b.write(tuple(Write(report('new-0',g,'new-0',w.states['held-2'],revision=1),0)for g in ('red','blue')))
  if phase=='revoke':b.write(tuple(Revoke(_receipt(w.body._active['new-1.'+g][0]))for g in ('red','blue')))
  t=perf_counter();sender=Endpoint(b);receiver=Endpoint(b);setup_ms=(perf_counter()-t)*1e3;assert sender.session is not receiver.session
  times=[[],[]];reads=[0,0];raw_bytes=packed_bytes=0;statuses={}
  for i,(r,p) in enumerate(forms):
   def slow():
    a=ref.issue_proposal(b,r,**p);c=pack_snapshot(a);return a,c,ref.receive_proposal(c,b,r,**p)
   def fast():
    a=sender.issue_proposal(r,**p);c=pack_snapshot(a);return a,c,receiver.receive_proposal(c,r,**p)
   methods=(slow,fast);res=[None,None]
   for j in (i%2,(i+1)%2):
    t=perf_counter();res[j]=methods[j]();times[j].append((perf_counter()-t)*1e3)
   assert res[0]==res[1] and res[0][2].canonical==res[0][0];raw_bytes+=len(res[0][0]);packed_bytes+=len(res[0][1]);status=res[0][2].status;statuses[status]=statuses.get(status,0)+1
   # Separate untimed counted pass for every matched transaction.
   for j,path in enumerate((ref_path,fast_path)):
    with patch(path,wraps=factual)as probe:assert methods[j]()==res[j];reads[j]+=probe.call_count
  peaks=[]
  for method in (slow,fast):
   tracemalloc.start();method();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks.append(peak)
  out.append(dict(phase=phase,requests=len(forms),exact=len(forms),rows_status=statuses,baseline_source_reads=reads[0],fast_source_reads=reads[1],setup_ms=setup_ms,baseline_total_ms=sum(times[0]),fast_total_ms=sum(times[1]),baseline_median_ms=median(times[0]),fast_median_ms=median(times[1]),raw_bytes=raw_bytes,packed_bytes=packed_bytes,traced_peak_baseline=peaks[0],traced_peak_fast=peaks[1]))
 return dict(seed=seed,n=n,carrier=kind,rows=out)
if __name__=='__main__':
 out=[];p=Path(__file__).with_name('results.json')
 for seed,n in CASES:
  for k in TYPES:
   x=run(seed,n,k);out.append(x);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,n,k,flush=True)
