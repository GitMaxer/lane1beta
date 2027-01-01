import time,tracemalloc,json,statistics
from pathlib import Path
from fixture27 import *
from adapter27 import *
from search27 import *
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_compact_sole_jan01.gate import source_cost
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap

def prof(fn):t=time.perf_counter_ns();x=fn();return x,time.perf_counter_ns()-t

def base_cost(a):
 m=a.m;b=a.body;raw=m.allocation();s=source_cost(b.owner,b.gate.incidence,b.gate.issued.root);numeric=raw['payload']+raw['directory']+raw['generation_and_epoch'];pins=8*len(m.pages)+128;stock=s['total']+numeric+pins;x=a.footprint();metadata=x['manifest_B']+x['cursor_metadata_B']+x['active_index_B']+x['anchor_int8_B']
 return x|dict(stock_combined_B=stock,stock_numeric_B=numeric,stock_source_B=s['total'],stock_gate_heap_B=heap(b.gate),factor_total_logical_B=stock+metadata+x['factor_pair_object_float_B'],flat_total_logical_B=stock+metadata+x['full_complement_matrix_B'],active_only_total_logical_B=stock+metadata+x['active_only_matrix_B'],descriptor_count=sum(a.shape),source_product_count=len(a.routes),qualified_product_count=len(a.active),complement_count=int(np.prod(a.shape))-len(a.routes))

def expected(q,phase):
 i=PHASES.index(phase);k=q['kind']
 if k=='old':return q['truth'] if i<5 else None
 if k=='old_revised':return q['truth'] if i>=5 and i!=6 else None
 if k in ('distant','noisy_distant','partial_distant'):return q['truth']
 if k in ('missing_combo','missing_mix'):return q['truth'] if 1<=i<8 else None
 if k in ('new_identity','new_role','new_context'):return q['truth'] if i>=PHASES.index(k) else None
 return None

def eval_frame(f,truth):
 correct=f.get('candidate')==truth and truth is not None
 false=f.get('candidate') is not None and not correct
 return bool(correct),bool(false)
def run(seed,theta):
 w,carrier_ns=prof(lambda:build(seed));a,boot_ns=prof(lambda:Adapter(w,theta));follower=Adapter(w,theta);queries=panel(w);phases=[];old_distant=None
 def iterator():
  yield 'initial',()
  yield from mutations(w)
 for phase,ops in iterator():
  delta=follow=None;un=fn=None
  if ops:
   delta,un=prof(lambda:a.update(ops));follow,fn=prof(lambda:follower.follow());require(a.manifest_sha==follower.manifest_sha,'independent current delta receiver roster mismatch')
   if phase=='same_cas_aba':require(delta['before'][1:]==delta['after'][1:] and delta['before'][0]<delta['after'][0],'source-only ABA should retain M and directory')
  full,full_ns=prof(lambda:Adapter(w,theta));require(a.manifest_sha==full.manifest_sha==follower.manifest_sha,'full current source proof differs from local update')
  # Source-derived proof for untouched distant actual route remains the same.
  distant=a.routes[w['distant']].wire()
  if old_distant is None:old_distant=distant
  else:require(distant==old_distant,'unrelated distant source proof changed')
  work,flat_boot_ns=prof(lambda:Flat(a));cost=base_cost(a);records=[]
  for j,q in enumerate(queries):
   p,prep_ns=prof(lambda:prepare(a,q));s,sn=prof(lambda:stripe(p));d,dn=prof(lambda:dense(p));f,fln=prof(lambda:work.full_query(p));act,an=prof(lambda:work.active_query(p));require(same(s,d) and same(s,f),'exact complete product top-two mismatch')
   out,on=prof(lambda:adjudicate(p,q,s));p2=prepare(full,q);r2=dense(p2);ind=adjudicate(p2,q,r2);require(encode(out)==encode(ind),'independent current full receiver query proof differs')
   active=adjudicate(p,q,act);truth=expected(q,phase);good,bad=eval_frame(out,truth);ag,ab=eval_frame(active,truth)
   # Installed source-only field/typed search (different objective) on a fixed sample.
   stock=None;stock_ns=None
   if q['kind'] in ('distant','missing_mix','new_identity'):
    stock,stock_ns=prof(lambda:stock_rank(full,p2,q))
   heaps=None
   if q['kind'] in ('missing_mix','distant') and phase in ('initial','new_context','same_cas_aba'):
    heaps={}
    for name,fnc in [('stripe',lambda:stripe(p)),('dense',lambda:dense(p)),('flat',lambda:work.full_query(p)),('active',lambda:work.active_query(p))]:
     tracemalloc.start();rr=fnc();_,heaps[name]=tracemalloc.get_traced_memory();tracemalloc.stop()
   records.append(dict(kind=q['kind'],truth=truth,target=q['target'],status=out['status'],winning_product=out['winning_product'],candidate=out['candidate'],rank=s,frame_sha=sha(out),source_proof=out['proof'],correct=good,false=bad,active_rank=act,active_status=active['status'],active_candidate=active['candidate'],active_correct=ag,active_false=ab,stock=stock,stock_ns=stock_ns,prep_ns=prep_ns,stripe_ns=sn,dense_ns=dn,flat_ns=fln,active_ns=an,source_adjudicate_ns=on,heap=heaps))
   print(seed,phase,q['kind'],out['status'],good,bad,'active',active['status'],ag,ab,flush=True)
   if phase in ('initial','new_combo','same_cas_aba') and q['kind']=='missing_mix':Path(f'example-{seed}-{phase}.json').write_bytes(encode(out))
  phases.append(dict(phase=phase,state=a.state,theta_sha=a.theta_sha,manifest_sha=a.manifest_sha,delta=delta,follow=follow,update_ns=un,follow_ns=fn,full_boot_ns=full_ns,flat_boot_ns=flat_boot_ns,footprint=cost,queries=records))
  print('phase complete',seed,phase,cost['source_product_count'],cost['complement_count'],delta and (delta['affected_anchors'],delta['affected_routes']),flush=True)
 meta=dict(seed=seed,width=w['width'],theta_sha=a.theta_sha,carrier_boot_ns=carrier_ns,index_boot_ns=boot_ns,queries=[dict(kind=q['kind'],target=q['target'],y=q['y'].tolist(),markers=tuple(v.rows for v in q['markers']),content=q['content'].rows) for q in queries])
 Path(f'meta-{seed}.json').write_bytes(encode(meta))
 for j in range(2):
  raw=encode(dict(meta=meta,phases=phases[j*5:(j+1)*5]));require(len(raw)<500000,'source evidence cap');Path(f'world-{seed}-{j}.json').write_bytes(raw)
 print('complete',seed,flush=True)

if __name__=='__main__':
 t=train();Path('theta.json').write_bytes(encode(t|dict(theta_sha=sha(t))));print('theta',sha(t),t['source_examples'],flush=True)
 for seed in SIZES:run(seed,t)
