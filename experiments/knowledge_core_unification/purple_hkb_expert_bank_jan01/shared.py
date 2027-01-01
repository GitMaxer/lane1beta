"""Equivalent exact residual reuse across experts; no change in candidate rule."""
import numpy as np,time,tracemalloc,json
from pathlib import Path
from factor import residual,Policy,score
from expert import score_bank
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.contract import encode
from panel import SPLITS

def shared(bank,field,spec):
 p=Policy(**spec['policy']);rows=[(key,*residual(field,other)) for key,(other,pins) in sorted(bank.items())];results=[]
 for wgt in spec['weights']:
  w=np.asarray(wgt);rank=[]
  for key,d,m in rows:
   c=1. if m.all() else float(w[m].sum())
   if c>0 and c>=p.min_coverage:rank.append((key,float((d[m]*w[m]).sum()/c),c))
  rank.sort(key=lambda r:(r[1],r[0]));best=rank[0] if rank else (None,None,0.);gap=rank[1][1]-best[1] if len(rank)>1 else 1. if rank else None;ok=bool(rank and p.enabled and best[1]<=p.max_distance and gap>=p.min_margin and gap>1e-8)
  results.append(dict(winner=best[0] if ok else None,score=best[1],margin=gap,coverage=best[2],status='candidate_only' if ok else 'uncertain' if rank else 'no_qualified_descriptor'))
 ids={r['winner'] for r in results if r['winner'] is not None};winner=next(iter(ids)) if len(ids)==1 else None;return dict(winner=winner,status='candidate_only' if winner else 'expert_disagreement' if len(ids)>1 else 'no_qualified_expert',experts=results)

def check():
 m=json.loads(Path('locked.json').read_bytes())['locked']['modes'];out=[]
 for seed in SPLITS['held']:
  base=json.loads(Path(f'held-{seed}-base.json').read_bytes());bank={f:{k:(Field(tuple((i,l,tuple(w)) for i,l,w in rows)),pins) for k,rows,pins in v} for f,v in base['descriptor_fields'].items()};inputs=sum((json.loads(Path(f'held-{seed}-{d}.json').read_bytes())['inputs'] for d in ('old','drift')),[]);arr=[(bank[r['factor']],Field(tuple((i,l,tuple(w)) for i,l,w in r['field'])),r) for r in inputs];result={}
  for name in ('frozen','pooled','dual'):
   result[name]={}
   for fn in (score_bank,shared):
    start=time.perf_counter_ns();actual=[fn(b,f,m[name][r['factor']]) for b,f,r in arr];ns=time.perf_counter_ns()-start;assert all(a==r['methods'][name] for a,(_,_,r) in zip(actual,arr))
    tracemalloc.start();probe=[fn(b,f,m[name][r['factor']]) for b,f,r in arr[:32]];_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();assert probe==actual[:32]
    result[name][fn.__name__]=dict(ns=ns,score32_peak_heap=peak,queries=len(arr),exact=len(arr))
  out.append(dict(seed=seed,results=result));print(seed,result,flush=True)
 Path('shared-benchmark.json').write_bytes(encode(out))
if __name__=='__main__':check()
