"""Post-lock exact residual sharing benchmark, no model retuning."""
import numpy as np,time,tracemalloc,json
from pathlib import Path
from factor import residual,Policy,sha
from stress import result,HELD,SPLITS
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.contract import encode

def shared(bank,marker,spec):
 p=Policy(**spec['policy']);rows=[(key,*residual(marker,other)) for key,(other,pins) in sorted(bank.items())];results=[]
 for wgt in spec['weights']:
  w=np.asarray(wgt);rank=[]
  for key,d,m in rows:
   c=1. if m.all() else float(w[m].sum())
   if c>0 and c>=p.min_coverage:rank.append((key,float((d[m]*w[m]).sum()/c),c))
  rank.sort(key=lambda r:(r[1],r[0]));best=rank[0] if rank else (None,None,0.);gap=rank[1][1]-best[1] if len(rank)>1 else 1. if rank else None;ok=bool(rank and p.enabled and best[1]<=p.max_distance and gap>=p.min_margin and gap>1e-8)
  results.append(dict(winner=best[0] if ok else None,score=best[1],margin=gap,coverage=best[2],status='candidate_only' if ok else 'uncertain' if rank else 'no_qualified_descriptor',veto_count=0))
 ids={r['winner'] for r in results if r['winner'] is not None};winner=next(iter(ids)) if len(ids)==1 else None;return dict(winner=winner,status='candidate_only' if winner else 'expert_disagreement' if len(ids)>1 else 'no_qualified_expert',experts=results)

def check():
 modes=json.loads(Path('locked.json').read_bytes())['locked']['modes'];out=[]
 for seed in SPLITS['held']:
  src=json.loads(Path(f'held-{seed}-initial-source.json').read_bytes());bank={f:{k:(Field(tuple((i,l,tuple(w)) for i,l,w in meta['paired'])),meta['pins']) for k,meta in vals.items()} for f,vals in src['descriptors'].items()};inputs=sum((json.loads(Path(f'held-{seed}-base-{d}.json').read_bytes())['inputs'] for d in HELD),[]);scores={r['index']:r['methods'] for d in HELD for r in json.loads(Path(f'held-{seed}-initial-{d}.json').read_bytes())['results']};arr=[(bank[r['factor']],Field(tuple((i,l,tuple(w)) for i,l,w in r['field'])),r) for r in inputs];res={}
  for n in ('pooled','dual','triple'):
   res[n]={}
   for name,fn in [('naive',lambda b,f,s:result(b,{},f,s)),('shared',shared)]:
    start=time.perf_counter_ns();actual=[fn(b,f,modes[n][r['factor']]) for b,f,r in arr];ns=time.perf_counter_ns()-start;assert all(sha(a)==scores[r['index']][n]['exact_score_sha'] for a,(_,_,r) in zip(actual,arr))
    tracemalloc.start();probe=[fn(b,f,modes[n][r['factor']]) for b,f,r in arr[:32]];_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();assert probe==actual[:32];res[n][name]=dict(ns=ns,score32_peak_heap=peak,queries=len(arr),exact=len(arr))
  out.append(dict(seed=seed,results=res));print(seed,res,flush=True)
 Path('shared-benchmark.json').write_bytes(encode(out))
if __name__=='__main__':check()
