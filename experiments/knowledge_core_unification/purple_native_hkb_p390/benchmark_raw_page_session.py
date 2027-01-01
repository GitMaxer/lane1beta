"""Actual raw page decode sharing vs stock batch/flat, repeated source graph fixture."""
import argparse,json,time,statistics
from pathlib import Path
from unittest.mock import patch
from collections import Counter
from ..hkb.hybrid_pages import HybridMemory,HybridPage
from .benchmark_composition_batch import build,method,sem,state,SPECS
from .raw_page_session import compose_many_raw

METHODS=('batch-hybrid','raw-shared-hybrid','batch-flat-eager','batch-flat-index')
def runmethod(m,t,req,k):
 if k!='raw-shared-hybrid':return method(m,t,req,k)
 b=compose_many_raw(m,t,t.fingerprint,req);assert b['status']=='complete_current'
 return b['receipts'],b['metrics']
def calls(m,t,req,k):
 c=Counter();unbind=HybridPage.unbind;content=HybridMemory.content_current
 def u(self,*a,**kw):c['actual_page_unbind_calls']+=1;return unbind(self,*a,**kw)
 def cc(self,*a,**kw):c['actual_full_content_validation_calls']+=1;return content(self,*a,**kw)
 with patch.object(HybridPage,'unbind',u),patch.object(HybridMemory,'content_current',cc):
  runmethod(m,t,req,k)
 return dict(c)
def run(reps=3):
 reports=[]
 for seed,n in SPECS:
  for w in (256,512):
   m,t,req,before,update=build(seed,n,w);phases=[]
   for phase in ('acquire','update'):
    expected=before if phase=='acquire'else update();pin=m.pin()
    # Full exact uncached independent receipts, not only same optimized comparator.
    hd,_=method(m,t,req,'uncached-hybrid');flat,_=method(m,t,req,'uncached-flat-eager')
    result={};sample={k:[]for k in METHODS};met={}
    for rep in range(reps if phase=='acquire'else 1):
     order=METHODS[rep%len(METHODS):]+METHODS[:rep%len(METHODS)]
     for k in order:
      cpu=time.process_time_ns();wall=time.perf_counter_ns();rs,metrics=runmethod(m,t,req,k)
      sample[k].append((time.process_time_ns()-cpu,time.perf_counter_ns()-wall));assert m.pin()==pin
      if k in result:assert rs==result[k]
      else:result[k]=rs;met[k]=metrics
    assert result['batch-hybrid']==result['raw-shared-hybrid']==hd and result['batch-flat-eager']==flat
    assert all(all(sem(r[i])==sem(hd[i])and r[i]['value']==expected[i]for i in range(len(expected)))for r in result.values())
    timing={k:dict(cpu_ms_median=statistics.median(v[0]for v in times)/1e6,wall_ms_median=statistics.median(v[1]for v in times)/1e6,repetitions=len(times),**met[k])for k,times in sample.items()}
    for k in ('batch-hybrid','raw-shared-hybrid','batch-flat-index'):timing[k]['actual_calls']=calls(m,t,req,k)
    assert timing['raw-shared-hybrid']['actual_calls']['actual_page_unbind_calls']==timing['raw-shared-hybrid']['page_decodes']
    assert timing['raw-shared-hybrid']['actual_calls']['actual_full_content_validation_calls']==2
    phases.append(dict(phase=phase,rows=len(req),positive=sum(v is not None for v in expected),refused=sum(v is None for v in expected),exact_raw_hybrid_receipts=len(req),exact_uncached_flat=len(req),memory=state(m),metrics=timing))
    print(seed,n,w,phase,len(req),'page-decodes',timing['batch-hybrid']['actual_calls']['actual_page_unbind_calls'],timing['raw-shared-hybrid']['actual_calls']['actual_page_unbind_calls'],flush=True)
   reports.append(dict(seed=seed,roots=n,width=w,phases=phases))
 return dict(scope='actual detached raw page decode sharing same frozen issued generation, previous independent source fixtures; no native ticks',physical_ticks=0,reports=reports)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--reps',type=int,default=3);a=p.parse_args();d=run(a.reps);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
