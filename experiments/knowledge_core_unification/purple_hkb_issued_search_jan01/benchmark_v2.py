"""New independent cohort, all 72-address flat controls receive max_pages=256.
No change to candidate ranking or source proof checks. Compare v1/v2 exact
same frames on each query, original query as baseline, timed separate calls.
"""
from pathlib import Path
from time import perf_counter
from statistics import median
import json,tracemalloc
from .benchmark import make,requests,TYPES
from .session import Session
from .session_v2 import SessionV2
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..hkb.bound_world import report
from ..hkb.body import _receipt
CASES=((20431,36),(20437,72))
def run(seed,n,kind):
 w,b=make(seed,n,kind);forms=requests(w,n,256);out=[]
 for phase in ('initial','acquire','revision','revoke'):
  if phase=='acquire': b.write(tuple(Write(report('new-'+str(i),g,'new-'+str(i),w.states['held-'+str(i)]),None)for i in range(2)for g in ('red','blue')))
  if phase=='revision': b.write(tuple(Write(report('new-0',g,'new-0',w.states['held-2'],revision=1),0)for g in ('red','blue')))
  if phase=='revoke':b.write(tuple(Revoke(_receipt(w.body._active['new-1.'+g][0]))for g in ('red','blue')))
  old=Session(b);new=SessionV2(b);times=[[],[],[]];reads=scores=0;statuses={}
  for i,(r,p) in enumerate(forms):
   calls=(lambda:b.propose(r,**p),lambda:old.propose(r,**p),lambda:new.propose(r,**p));res=[None]*3
   # rotate ordered calls, shared same immutable source and geometry; no
   # answer-conditioned selection and no threshold changes.
   for j in ((i%3,(i+1)%3,(i+2)%3)):
    t=perf_counter();res[j]=calls[j]();times[j].append((perf_counter()-t)*1e3)
   a=res[0];x,m=res[1];y,z=res[2];assert a.wire()==x.wire()==y.wire()and m==z;reads+=z.displayed_source_reads;scores+=z.eligible_scores;statuses[a.status]=statuses.get(a.status,0)+1
  cap=[];r,p=forms[-3]
  for call in (lambda:b.propose(r,**p),lambda:old.propose(r,**p),lambda:new.propose(r,**p)):
   tracemalloc.start();call();_,a=tracemalloc.get_traced_memory();tracemalloc.stop();cap.append(a)
  out.append(dict(phase=phase,requests=len(forms),exact=len(forms),baseline_total_ms=sum(times[0]),v1_total_ms=sum(times[1]),v2_total_ms=sum(times[2]),baseline_median_ms=median(times[0]),v1_median_ms=median(times[1]),v2_median_ms=median(times[2]),source_reads=reads,eligible_scores=scores,statuses=statuses,peaks=cap))
 return dict(seed=seed,n=n,carrier=kind,rows=out)
if __name__=='__main__':
 out=[];p=Path(__file__).with_name('results_v2.json')
 for seed,n in CASES:
  for kind in TYPES:
   x=run(seed,n,kind);out.append(x);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,n,kind,flush=True)
