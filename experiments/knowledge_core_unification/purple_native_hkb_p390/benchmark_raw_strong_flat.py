"""Fairer exact-flat source field controls with same bounded validation budget."""
import argparse,json,statistics,time
from pathlib import Path
from .benchmark_composition_batch import build,method,sem,SPECS,state
from .raw_page_session import compose_many_raw
METHODS=('raw-hybrid','raw-flat-index','raw-flat-eager')
def execute(m,t,req,k):
 r=compose_many_raw(m,t,t.fingerprint,req,flat_fields=k!='raw-hybrid',graph_strategy='flat'if k=='raw-flat-eager'else 'source_index')
 assert r['status']=='complete_current'and r['metrics']['full_issued_validations']==2
 if k!='raw-hybrid':assert r['metrics']['page_decodes']==0
 return r['receipts'],r['metrics']
def run(reps=3):
 reports=[]
 for seed,n in SPECS:
  for w in (256,512):
   m,t,req,before,update=build(seed,n,w);phases=[]
   for phase in ('acquire','update'):
    expected=before if phase=='acquire'else update();pin=m.pin()
    # Strong exact uncached independent reference keeps complete original wire.
    hd,_=method(m,t,req,'uncached-hybrid');flat,_=method(m,t,req,'uncached-flat-eager')
    rows={};samples={k:[]for k in METHODS};met={}
    for i in range(reps if phase=='acquire'else 1):
     order=METHODS[i%3:]+METHODS[:i%3]
     for k in order:
      cpu=time.process_time_ns();wall=time.perf_counter_ns();rs,metrics=execute(m,t,req,k)
      samples[k].append((time.process_time_ns()-cpu,time.perf_counter_ns()-wall));assert m.pin()==pin
      if k in rows:assert rs==rows[k]
      else:rows[k]=rs;met[k]=metrics
    assert rows['raw-hybrid']==hd and rows['raw-flat-eager']==flat
    assert all(all(sem(r[i])==sem(hd[i])and r[i]['value']==expected[i]for i in range(len(expected)))for r in rows.values())
    timing={k:dict(cpu_ms_median=statistics.median(v[0]for v in times)/1e6,wall_ms_median=statistics.median(v[1]for v in times)/1e6,repetitions=len(times),**met[k])for k,times in samples.items()}
    phases.append(dict(phase=phase,rows=len(req),positive=sum(v is not None for v in expected),refused=sum(v is None for v in expected),full_exact_hybrid=len(req),full_exact_flat=len(req),memory=state(m),metrics=timing))
    print(seed,n,w,phase,len(req),*[round(timing[k]['cpu_ms_median'],2)for k in METHODS],flush=True)
   reports.append(dict(seed=seed,roots=n,width=w,phases=phases))
 return dict(scope='same bounded issued validation budget, actual raw hybrid vs exact flat (same index + eager independent graph), standalone flat may avoid issuance validation entirely',physical_ticks=0,reports=reports)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--reps',type=int,default=3);a=p.parse_args();d=run(a.reps);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
