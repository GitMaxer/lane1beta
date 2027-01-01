"""Exact factored product matrix and canonical vectorized top-two."""
import time,tracemalloc,json,sys
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.lattice import Field
from geometry26 import *
from solver26 import *
from bench26 import same,prof

def factored(p):
 a=p.w.A[:,p.active];o=p.w.O[:,p.active];scores=((a*p.y)@o.T+p.side).ravel()
 ranked=np.round(scores,12);top=int(np.argmax(ranked));ranked[top]=-np.inf;runner=int(np.argmax(ranked));r=p.result((top,runner),(scores[top],scores[runner]))
 return r,dict(comparisons=len(scores),coords=len(scores)*len(p.active),product_materialized=False,codebook_required_B=p.w.A.nbytes+p.w.O.nbytes,side_B=p.side.nbytes)
def q_from(r):
 return dict(kind=r['kind'],j=r['j'],truth=tuple(r['truth']),target=r['target'],alternate=r['alternate'],y=np.asarray(r['y'],dtype=float),qc=np.asarray(r['qc'],dtype=float),qr=np.asarray(r['qr'],dtype=float),cue=Field(tuple((i,l,tuple(w)) for i,l,w in r['cue'])))
def run_original():
 out=[]
 for seed in SIZES:
  b=Book(build(seed));w=Work(b)
  for part in range(3):
   original=json.loads(Path(f'world-{seed}-{part}.json').read_bytes())
   for r in original['rows']:
    q=q_from(r);p=w.prepare(q);(f,c),ns=prof(lambda:factored(p));require(same(f,r['flat']),'exact stronger factored control differs from original held flat')
    heap=None
    if r['j']==0:
     tracemalloc.start();d= factored(p);_,heap=tracemalloc.get_traced_memory();tracemalloc.stop()
    out.append(dict(seed=seed,kind=r['kind'],j=r['j'],result=f,cost=c,ns=ns,heap=heap,original_flat_ns=r['flat_ns'],original_event4_ns=next(x['ns'] for x in r['methods'] if x['method']=='event-4')))
  print('strong original exact',seed,flush=True)
 Path('strong-original.json').write_bytes(encode(out))
def run_fresh():
 for seed,shape in ((77201,(256,4,64)),(77203,(512,6,64))):
  src,source_ns=prof(lambda:build(seed,shape));b,book_ns=prof(lambda:Book(src));w,work_ns=prof(lambda:Work(b));rows=[]
  for j,q in enumerate(panel(b,seed)):
   if q['j']>=2:continue
   p,prepare_ns=prof(lambda:w.prepare(q));(a,ac),an=prof(lambda:flat(p));(f,fc),fn=prof(lambda:factored(p));(bb,bc),bn=prof(lambda:exact_bound(p));require(same(a,f) and same(a,bb),'fresh exact factor/bound mismatch')
   source_proof=b.verify_candidate(a['top']) if a['status']=='candidate_only' else None;res=[]
   for s in (2,4):
    (r,rc),rn=prof(lambda:resonance(p,s,seed+j));(m,mc),mn=prof(lambda:beam(p,rc['comparisons']))
    for name,x,cost,ns in [('event-'+str(s),r,rc,rn),('beam-'+str(s),m,mc,mn)]:
     hit=x['top']==a['top'];cert=x['status']=='candidate_only' and a['status']=='candidate_only' and hit
     res.append(dict(method=name,out=x,cost=cost,ns=ns,candidate=cert,exact_top=hit,unsafe=x['status']=='candidate_only' and not cert))
   rows.append(dict(kind=q['kind'],j=q['j'],truth=q['truth'],target=q['target'],alternate=q['alternate'],y=q['y'].tolist(),qc=q['qc'].tolist(),qr=q['qr'].tolist(),cue=q['cue'].rows,prep_ns=prepare_ns,flat=a,flat_cost=ac,flat_ns=an,factored=f,factored_cost=fc,factored_ns=fn,bound=bb,bound_cost=bc,bound_ns=bn,proof=source_proof,methods=res))
   print('fresh scale',seed,q['kind'],q['j'],a['status'],fn/1e6,an/1e6,flush=True)
  meta=dict(seed=seed,shape=b.shape,width=b.m.width,audit=b.audit(),source_state=b.state,source_ns=source_ns,book_ns=book_ns,work_ns=work_ns,factored_required_B=w.A.nbytes+w.O.nbytes,flat_required_B=w.flat.nbytes)
  raw=encode(dict(meta=meta,rows=rows));require(len(raw)<500000,'fresh scale evidence cap');Path(f'strong-fresh-{seed}.json').write_bytes(raw)
if __name__=='__main__':run_original();run_fresh()
