import argparse,json,time
from pathlib import Path
from ..blue_wave17_junction.benchmark import FACETS
from ..blue_wave17_junction.junction import fit
from ..global_merge.experience_core import ExperienceCore
from .extend_benchmark import fixture,metrics
from .compact import compile
from .weighted import append
from .extend import append as exact_append

def run(seed,kind):
 old,fq,cq,p,nf,nc,h0,h1=fixture(seed,kind,n=144,m=96,n2=96,m2=72,h=48);_,models,cal=fit(old,fq,cq,FACETS);m=models['junction'];tr=compile(old,m,fq,cq);pre=(metrics(old,m,h0,seed),metrics(old,m,h1,seed+7));new=ExperienceCore.restore(old.snapshot());
 for start in range(0,len(p),256):new.revise(p[start:start+256],expected_digest=new.digest())
 rows={}
 for name,fn in [('exact',exact_append),('weighted',append)]:
  t=time.perf_counter()
  try:
   x,r=fn(new,tr,fq,cq,nf,nc);model=x.model if name=='exact'else x.predictive;post=(metrics(new,model,h0,seed),metrics(new,model,h1,seed+7));status='admitted';report=r
  except ValueError as e:post=None;status='refused';report={'reason':str(e),**getattr(e,'receipt',{})}
  rows[name]=dict(status=status,receipt=report,post=post,ms=(time.perf_counter()-t)*1e3)
 return dict(seed=seed,kind=kind,pre=pre,rows=rows,actual_source_records=2*(144+96+96+72+96),native_ticks=0)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();rows=[]
 for seed in (11941,11953,11969):
  for kind in ('balanced','stable','noisy','shift'):
   r=run(seed,kind);rows.append(r);print(seed,kind,{k:(v['status'],v['receipt'].get('selected'),v['receipt'].get('reason'))for k,v in r['rows'].items()},flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
