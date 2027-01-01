import json,time,sys,tracemalloc
from pathlib import Path
from scale_fixture import *
from adapter27 import Adapter
from search27 import panel,adjudicate
from tiled28 import *
from packed28 import Packed
from bench28 import get_theta,prof,memory
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from factor import sha

def run(seed,theta):
 orig={p['phase']:p for part in range(3) for p in json.loads(Path(f'world-{seed}-{part}.json').read_bytes())['phases']}
 w=build_scale(seed);a=Adapter(w,theta);follower=Adapter(w,theta);z,zboot=prof(lambda:Packed(a));queries={q['kind']:q for q in panel(w)};rows=[]
 def sequence():
  yield 'initial',()
  yield from mutations(w)
 for phase,ops in sequence():
  delta=follow=None;old=z;packed_boot=None
  if ops:
   delta,un=prof(lambda:a.update(ops));follow,fn=prof(lambda:follower.follow());stale=False
   try:old.current()
   except ValueError:stale=True
   require(stale,'prior source packed index still current')
   z,packed_boot=prof(lambda:Packed(a,old));require(z.reuse==(delta['numeric_reuse']['pair'],delta['numeric_reuse']['object_matrix']),'packed numeric reuse differs from exact current anchors')
  full,full_ns=prof(lambda:Adapter(w,theta));require(a.manifest_sha==follower.manifest_sha==full.manifest_sha==orig[phase]['manifest_sha'],'hardened scale source manifest mismatch')
  origrows=orig[phase]['queries'];rr=[]
  for x in origrows:
   q=queries[x['kind']];p=prepare(a,q);rank,dn=prof(lambda:dense(p));tr,tc=tiled(p);br,bc,cert=bnb(p);require(same(rank,tr) and same(rank,br) and same(rank,x['rank']) and sha(cert)==x['bnb_cert_sha'],'hardened current exact rank/certificate replay differs')
   r,pc= None,None
   (r,pc),pn=prof(lambda:z.query(p));require(same(rank,r),'exact packed same-input top-two mismatch')
   p2=prepare(full,q);require(independent_certificate(p2,cert),'hardened direct current omitted proof mismatch')
   frame=adjudicate(p,q,rank);recv=adjudicate(p2,q,dense(p2));require(sha(frame)==x['frame_sha'] and encode(frame)==encode(recv),'hardened packed/current source frame replay mismatch')
   hp=None
   if x['heap'] is not None:
    tracemalloc.start();d=z.query(p);_,hp=tracemalloc.get_traced_memory();tracemalloc.stop()
   rr.append(dict(kind=q['kind'],sha=sha(frame),cert_sha=sha(cert),rank=r,packed=pc,packed_ns=pn,dense_ns=dn,heap=hp,packed_source_pin=z.manifest,prior_dense_ns=x['dense_ns'],prior_tiled_ns=x['tiled_ns'],prior_bnb_ns=x['bnb_ns']))
  mem=memory(a);packed_heap=heap((z.pair,z.obj,z.signatures,z.axes,z.state,z.manifest,z.reuse));mem['packed_index_required_heap_B']=packed_heap;mem['packed_total_component_heap_B']=mem['stock_heap_B']+mem['shared_adapter_heap_B']+heap((z.pair,z.obj));mem['packed_index_B']=z.bytes()
  rows.append(dict(phase=phase,manifest_sha=a.manifest_sha,packed_reuse=z.reuse,packed_boot_ns=zboot if phase=='initial' else packed_boot,source_full_ns=full_ns,memory=mem,queries=rr));print(seed,phase,'exact replay packed',len(rr),'index B',z.bytes(),'reuse',z.reuse,flush=True)
 raw=encode(dict(seed=seed,phases=rows));require(len(raw)<500000,'final replay evidence cap');Path(f'packed-replay-{seed}.json').write_bytes(raw)
if __name__=='__main__':
 t=get_theta()
 for seed in tuple(map(int,sys.argv[1:])) or SCALES:run(seed,t)
