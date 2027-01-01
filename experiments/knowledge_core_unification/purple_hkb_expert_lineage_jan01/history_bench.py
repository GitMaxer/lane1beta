import time,json,tracemalloc
from pathlib import Path
from bench import issue,lock,fresh_ops
from panel import create,SPLITS
from lineage import query
from history import exact_sticky
from experiments.knowledge_core_unification.hkb.contract import encode
from factor import sha
train=[create(s,'train') for s in SPLITS['train']];cal=[create(s,'cal') for s in SPLITS['cal']];w=create(67117,'held');cap,base,a,c=issue(train,cal,lock());starts={n:len(body.owner._journal) for n,body,reg in cap.items};tw=train[0];cap.update(f'train-{tw["seed"]}',fresh_ops(tw,'unrelated'));rows=[next(r for r in w['rows'] if r['factor']==f and r['domain']=='old' and r['kind']=='clean') for f in ('context','role')];out=[]
for row in rows:
 def q(mode):
  valid=cap.validity() if mode=='incremental' else exact_sticky(cap.items,base,starts);obj=query(w['interface'],w['registry'],w['registry'][0],7,('content','content2'),row,cap.policy,valid)
  if mode=='incremental':cap.current()
  return obj
 vals={}
 for mode in ('incremental','history_no_cache'):
  t=time.perf_counter_ns();a=q(mode);ns=time.perf_counter_ns()-t;tracemalloc.start();b=q(mode);_,heap=tracemalloc.get_traced_memory();tracemalloc.stop();assert sha(a)==sha(b);vals[mode]=dict(ns=ns,peak_heap=heap,proof_sha=sha(a),winner=a['winner'])
 assert vals['incremental']['proof_sha']==vals['history_no_cache']['proof_sha'];out.append(dict(factor=row['factor'],results=vals))
Path('history-benchmark.json').write_bytes(encode(dict(seed=w['seed'],results=out)));print(out,flush=True)
