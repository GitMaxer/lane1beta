"""Small two-width raw existing-Walsh factor compatibility/strong-flat control."""
import argparse,json,time,statistics
import numpy as np
from pathlib import Path
from .benchmark_composition_batch import build,sem
from .raw_page_session import compose_many_raw
from .raw_walsh_compat import compose_compat,WalshCache
METHODS=('raw-stock','raw-walsh-cold','raw-walsh-warm','raw-flat-index')
def operator():return WalshCache(factor_budget=192<<10,pair_budget=64<<10,work_budget=8<<20,affine=False)
def run():
 reports=[]
 for w in (256,512):
  m,t,q,before,update=build(14711,24,w);cache=operator();phases=[]
  for phase in ('acquire','update'):
   expected=before if phase=='acquire'else update();pin=m.pin()
   ref=compose_many_raw(m,t,t.fingerprint,q)
   # Explicit stock raw page audit before performance measurement.
   audit=compose_compat(m,t,t.fingerprint,q,cache,audit=True);assert audit['receipts']==ref['receipts']
   samples={k:[]for k in METHODS};met={}
   for rep in range(3):
    order=METHODS[rep:]+METHODS[:rep]
    for k in order:
     cpu=time.process_time_ns();wall=time.perf_counter_ns()
     if k=='raw-stock':r=compose_many_raw(m,t,t.fingerprint,q)
     elif k=='raw-flat-index':r=compose_many_raw(m,t,t.fingerprint,q,flat_fields=True)
     else:r=compose_compat(m,t,t.fingerprint,q,operator()if k=='raw-walsh-cold'else cache)
     samples[k].append((time.process_time_ns()-cpu,time.perf_counter_ns()-wall));assert m.pin()==pin
     if k!='raw-flat-index':assert r['receipts']==ref['receipts']
     else:assert all(sem(a)==sem(b)for a,b in zip(r['receipts'],ref['receipts']))
     assert all(x['value']==e for x,e in zip(r['receipts'],expected));met[k]=r['metrics']
   timing={k:dict(cpu_ms_median=statistics.median(v[0]for v in times)/1e6,wall_ms_median=statistics.median(v[1]for v in times)/1e6,**met[k])for k,times in samples.items()}
   phases.append(dict(phase=phase,rows=len(q),exact_all_raw_receipts=len(q),strong_flat_semantic=len(q),signal_bytes=sum(len(p.signal)for p in m.interface.gate.issued.memory.blocks),audit=audit['metrics'],timing=timing,operator_cache=cache.accounting()))
   print(w,phase,'exact receipts',len(q),*[round(timing[k]['cpu_ms_median'],2)for k in METHODS],flush=True)
  reports.append(dict(width=w,phases=phases))
 return dict(scope='small raw existing Walsh full-geometry operator compatibility, no repacking/signal change, same fixture',physical_ticks=0,reports=reports)
def numpy_scalar(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();d=run();a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False,default=numpy_scalar)+'\n')
if __name__=='__main__':main()
