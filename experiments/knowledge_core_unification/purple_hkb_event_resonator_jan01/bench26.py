import time,statistics,tracemalloc
from pathlib import Path
from geometry26 import *
from solver26 import *
from experiments.knowledge_core_unification.hkb.contract import encode,require

def prof(fn):t=time.perf_counter_ns();x=fn();return x,time.perf_counter_ns()-t
def same(a,b):
 return a['top']==b['top'] and a['runner']==b['runner'] and a['status']==b['status'] and abs(a['score']-b['score'])<1e-11 and abs(a['margin']-b['margin'])<1e-11

def run(seed):
 w,source_ns=prof(lambda:build(seed));book,book_ns=prof(lambda:Book(w));work,work_ns=prof(lambda:Work(book));rows=[]
 print('source',seed,book.shape,len(book.m.pages),book.audit(),flush=True)
 for j,q in enumerate(panel(book,seed)):
  p,prepare_ns=prof(lambda:work.prepare(q));(a,ac),flat_ns=prof(lambda:flat(p));(b,bc),bound_ns=prof(lambda:exact_bound(p));require(same(a,b),'exact bounded complete top-two mismatch')
  proof=None;proof_ns=None
  if a['status']=='candidate_only':proof,proof_ns=prof(lambda:book.verify_candidate(a['top']))
  source_good=a['status']=='candidate_only' and len(q['truth'])==1 and a['top']==q['truth'][0];source_false=a['status']=='candidate_only' and not source_good
  results=[]
  for s in STARTS:
   (r,rc),rn=prof(lambda:resonance(p,s,seed+j));(beamr,beamc),bn=prof(lambda:beam(p,rc['comparisons']))
   for name,out,cost,ns in [('event-'+str(s),r,rc,rn),('beam-'+str(s),beamr,beamc,bn)]:
    hit=out['top']==a['top'];local=out['status']=='candidate_only';certified=local and a['status']=='candidate_only' and hit
    results.append(dict(method=name,out=out,cost=cost,ns=ns,exact_top=hit,unsafe_local_unique=local and not certified,certified=certified,correct=certified and source_good,false=certified and source_false))
  (r,rc),rn=prof(lambda:resonance(p,4,seed+j,True));hit=r['top']==a['top'];local=r['status']=='candidate_only';certified=local and a['status']=='candidate_only' and hit
  results.append(dict(method='synchronous-4',out=r,cost=rc,ns=rn,exact_top=hit,unsafe_local_unique=local and not certified,certified=certified,correct=certified and source_good,false=certified and source_false))
  heap=None
  if j in (0,12,24,36):
   heap={}
   for name,fn in [('flat',lambda:flat(p)),('bound',lambda:exact_bound(p)),('event4',lambda:resonance(p,4,seed+j)),('beam4',lambda:beam(p,next(x['cost']['comparisons'] for x in results if x['method']=='event-4')))]:
    tracemalloc.start();d=fn();_,heap[name]=tracemalloc.get_traced_memory();tracemalloc.stop()
  rows.append(dict(kind=q['kind'],j=q['j'],truth=q['truth'],target=q['target'],alternate=q['alternate'],y=q['y'].tolist(),qc=q['qc'].tolist(),qr=q['qr'].tolist(),cue=q['cue'].rows,coverage=p.coverage,flat=a,flat_cost=ac,flat_ns=flat_ns,bound=b,bound_cost=bc,bound_ns=bound_ns,prepare_ns=prepare_ns,proof=proof,proof_ns=proof_ns,exact_correct=source_good,exact_false=source_false,methods=results,heap=heap))
  print(seed,j,q['kind'],a['status'],a['top'],source_good,source_false,[(x['method'],x['exact_top'],x['unsafe_local_unique'],x['cost']['comparisons']) for x in results if x['method'] in ('event-2','event-4','beam-4')],flush=True)
 meta=dict(seed=seed,width=w['width'],shape=book.shape,source_ns=source_ns,book_ns=book_ns,work_ns=work_ns,audit=book.audit(),page_count=len(book.m.pages),source_state=book.state,float_work_B=sum(a.nbytes for a in (work.A,work.O,work.flat,work.C,work.R,work.l,work.p)),query_count=len(rows))
 Path(f'meta-{seed}.json').write_bytes(encode(meta))
 for part in range(3):
  raw=encode(dict(meta=meta,rows=rows[part*14:(part+1)*14]));require(len(raw)<500000,'evidence file cap');Path(f'world-{seed}-{part}.json').write_bytes(raw)
 print('complete',seed,flush=True)
if __name__=='__main__':
 for seed in SIZES:run(seed)
