import json,time,statistics,tracemalloc
from pathlib import Path
from scale_fixture import *
from adapter27 import Adapter
from search27 import panel,prepare,adjudicate,same,dense
from tiled28 import *
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from factor import sha
THETA_PIN='6ee23a2bc0c5ee59bb3584989fb29332e5c124520165e1f102cc3c84811eee76'
def prof(fn):t=time.perf_counter_ns();x=fn();return x,time.perf_counter_ns()-t
def get_theta():
 # Reuse actual independently source-fit frozen Wave27 weights; exact hash check.
 path=Path(__file__).parent.parent/'purple-hkb-partial-factor-adapter-jan01'/'theta.json';raw=json.loads(path.read_bytes());expected=raw.pop('theta_sha');require(expected==THETA_PIN==sha(raw),'trusted frozen Theta mismatch');return raw
def memory(a):
 seen=set();stock=heap(a.body.gate,seen);common=heap((a.records,a.slots,a.routes,a.axes,a.banks,a.dims,a.active,a.manifest,a.theta,a.weights,a.blocked,a.cursor.sources,a.cursor.events),seen);factor=heap((a.A,a.O),seen)
 return a.footprint()|dict(stock_heap_B=stock,shared_adapter_heap_B=common,factor_matrix_heap_B=factor,total_factor_heap_B=stock+common+factor,possible_products=int(np.prod(a.shape)),active_routes=len(a.routes),qualified_routes=len(a.active),unobserved_complement=int(np.prod(a.shape))-len(a.routes),hypothetical_materialized_flat_B=int(np.prod(a.shape))*a.m.width*8)
def expected(q,phase):
 i=PHASES.index(phase);k=q['kind']
 if k=='old':return q['truth'] if i<PHASES.index('local_revision') else None
 if k=='old_revised':return q['truth'] if i>=PHASES.index('local_revision') and phase!='weak_competitor' else None
 if k in ('distant','noisy_distant','partial_distant'):return q['truth']
 if k in ('missing_combo','missing_mix'):return q['truth'] if PHASES.index('new_combo')<=i<PHASES.index('revoke_combo') else None
 if k in ('new_identity','new_role','new_context'):return q['truth'] if i>=PHASES.index(k) else None
 return None
def opt_eval(f,truth):
 good=f.get('candidate')==truth and truth is not None
 return bool(good),bool(f.get('candidate') is not None and not good)
def run(seed,theta):
 w,carrier_ns=prof(lambda:build_scale(seed));a,boot_ns=prof(lambda:Adapter(w,theta));follower=Adapter(w,theta);queries={q['kind']:q for q in panel(w)};phases=[];old_distant=a.routes[w['distant']].wire()
 print('source scale',seed,a.shape,len(a.routes),memory(a),flush=True)
 def iterator():
  yield 'initial',()
  yield from mutations(w)
 for phase,ops in iterator():
  delta=follow=None;un=fn=None
  if ops:
   delta,un=prof(lambda:a.update(ops));follow,fn=prof(lambda:follower.follow());require(a.manifest_sha==follower.manifest_sha,'independent current delta source roster differs')
   if phase in ('source_only_note','source_only_revoke','same_cas_aba'):
    require(delta['before'][1:]==delta['after'][1:] and delta['before'][0]<delta['after'][0] and delta['affected_anchors']==delta['affected_routes']==0 and all(delta['numeric_reuse'].values()),'source-only state must rotate epoch not M/anchor geometry')
  full,full_ns=prof(lambda:Adapter(w,theta));require(a.manifest_sha==full.manifest_sha==follower.manifest_sha,'direct source-complete current roster differs from local receiver');require(a.routes[w['distant']].wire()==old_distant,'unrelated distant current source proof changed')
  cost=memory(a);rows=[]
  selected=tuple(queries) if phase in FULL else FOCUS[phase]
  for kind in selected:
   q=queries[kind];p,pn=prof(lambda:prepare(a,q));rank,dn=prof(lambda:dense(p));(r,tc),tn=prof(lambda:tiled(p));(br,bc,cert),bn=prof(lambda:bnb(p));require(same(rank,r) and same(rank,br),'exact full complement top-two mismatch')
   # Independent complete live source receiver validates all actual omitted competitor
   # certificate intervals and exact candidate ranking.
   p2=prepare(full,q);verify,cv=prof(lambda:independent_certificate(p2,cert));require(verify,'independent omitted competitor proof mismatch')
   frame,an=prof(lambda:adjudicate(p,q,rank));ind=adjudicate(p2,q,dense(p2));require(encode(frame)==encode(ind),'independent current source frame mismatch')
   ar,ac=active_only(p);active=adjudicate(p,q,ar);truth=expected(q,phase);good,bad=opt_eval(frame,truth);ag,ab=opt_eval(active,truth)
   heap_sample=None
   if (phase,kind) in (('initial','missing_mix'),('initial','unknown'),('weak_competitor','mixed_existing'),('same_cas_aba','distant')):
    heap_sample={}
    for name,fun in [('dense',lambda:dense(p)),('tiled',lambda:tiled(p)),('bnb',lambda:bnb(p)),('active',lambda:active_only(p))]:
     tracemalloc.start();d=fun();_,heap_sample[name]=tracemalloc.get_traced_memory();tracemalloc.stop()
    # Full transparent compact per-tile actual omitted competitor certificate on selected queries only.
    raw=encode(dict(source_frame=frame,certificate=cert));require(len(raw)<500000,'representative omitted certificate cap');Path(f'certificate-{seed}-{phase}-{kind}.json').write_bytes(raw)
   rows.append(dict(kind=kind,truth=truth,target=q['target'],status=frame['status'],candidate=frame['candidate'],winning_product=frame['winning_product'],source_proof=frame['proof'],frame_sha=sha(frame),correct=good,false=bad,rank=rank,tiled_rank=r,bnb_rank=br,tiled=tc,bnb=bc,bnb_cert_sha=sha(cert),max_omitted_upper=cert['max_omitted_upper'],cert_verified=True,dense_ns=dn,tiled_ns=tn,bnb_ns=bn,certificate_verify_ns=cv,prepare_ns=pn,source_adjudicate_ns=an,active_rank=ar,active_status=active['status'],active_candidate=active['candidate'],active_correct=ag,active_false=ab,active_cost=ac,heap=heap_sample))
   print(seed,phase,kind,frame['status'],good,bad,'omitted',bc['omitted_count'],'of',bc['products'],'work',bc['coords'],'vs',tc['coords'],'ms',round(dn/1e6,2),round(tn/1e6,2),round(bn/1e6,2),flush=True)
  phases.append(dict(phase=phase,state=a.state,theta_sha=a.theta_sha,manifest_sha=a.manifest_sha,delta=delta,follow=follow,update_ns=un,follow_ns=fn,full_boot_ns=full_ns,memory=cost,queries=rows))
  print('phase complete',seed,phase,cost['possible_products'],cost['qualified_routes'],flush=True)
 meta=dict(seed=seed,width=w['width'],theta_sha=a.theta_sha,carrier_boot_ns=carrier_ns,index_boot_ns=boot_ns,queries=[dict(kind=q['kind'],target=q['target'],y=q['y'].tolist(),markers=tuple(v.rows for v in q['markers']),content=q['content'].rows) for q in queries.values()])
 raw=encode(meta);require(len(raw)<500000,'input evidence cap');Path(f'meta-{seed}.json').write_bytes(raw)
 for n in range(3):
  raw=encode(dict(seed=seed,width=w['width'],theta_sha=a.theta_sha,phases=phases[n*4:(n+1)*4]));require(len(raw)<500000,'phase evidence cap');Path(f'world-{seed}-{n}.json').write_bytes(raw)
 print('complete',seed,flush=True)
if __name__=='__main__':
 t=get_theta();print('theta',sha(t),flush=True)
 for seed in SCALES:run(seed,t)
