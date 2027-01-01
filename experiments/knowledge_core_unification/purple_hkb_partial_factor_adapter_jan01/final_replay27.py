import json,time
from pathlib import Path
from fixture27 import *
from adapter27 import *
from search27 import *
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from bench27 import prof,base_cost

def actual_heap(a,flat):
 # Unique reachable object accounting; exclude fixture-provider latent data and
 # shared stock Gate already counted, but include derived proof/cache, cursor,
 # field/anchor copies, Θ and active source roster in both exact lanes.
 seen=set();stock=heap(a.body.gate,seen)
 common=heap((a.records,a.slots,a.routes,a.axes,a.banks,a.dims,a.active,a.manifest,a.theta,a.weights,a.blocked,a.cursor.sources,a.cursor.events),seen)
 factor=heap((a.A,a.O),set(seen));full=heap(flat.full,set(seen));active=heap((flat.active,flat.active_ids),set(seen))
 return dict(stock_heap_B=stock,shared_adapter_heap_B=common,factor_matrix_heap_B=factor,flat_matrix_heap_B=full,active_only_matrix_heap_B=active,factor_total_heap_B=stock+common+factor,flat_total_heap_B=stock+common+full,active_only_total_heap_B=stock+common+active)

def run():
 theta=train();orig=json.loads(Path('theta.json').read_bytes());require(sha(theta)==orig['theta_sha'],'frozen actual marker fit replay mismatch')
 for seed in SIZES:
  expected={p['phase']:p for part in (0,1) for p in json.loads(Path(f'world-{seed}-{part}.json').read_bytes())['phases']}
  w=build(seed);a=Adapter(w,theta);follower=Adapter(w,theta);queries=panel(w);out=[]
  def sequence():
   yield 'initial',()
   yield from mutations(w)
  for phase,ops in sequence():
   update=follow=None;delta_record=follow_record=None
   if ops:
    delta_record,update=prof(lambda:a.update(ops));follow_record,follow=prof(lambda:follower.follow())
   full,full_ns=prof(lambda:Adapter(w,theta));require(a.manifest_sha==follower.manifest_sha==full.manifest_sha==expected[phase]['manifest_sha'],'hardened full source roster replay mismatch')
   flat=Flat(a);mem=actual_heap(a,flat);rows=[]
   for q,z in zip(queries,expected[phase]['queries'],strict=True):
    p=prepare(a,q);r,ns=prof(lambda:stripe(p));d=dense(p);fl=flat.full_query(p);require(same(r,d) and same(r,fl),'hardened exact source product ranking differs')
    f,admit_ns=prof(lambda:admit(a,q,r));require(sha(f)==z['frame_sha'],'hardened current frame hash mismatch')
    p2=prepare(full,q);r2=dense(p2);recv=adjudicate(p2,q,r2);require(encode(recv)==encode(f),'hardened independent current proof mismatch')
    rows.append(dict(kind=q['kind'],sha=sha(f),status=f['status'],stripe_ns=ns,admit_ns=admit_ns))
   out.append(dict(phase=phase,manifest_sha=a.manifest_sha,update_ns=update,follow_ns=follow,full_ns=full_ns,memory=mem,update_record=delta_record,follow_record=follow_record,rows=rows));print(seed,phase,'exact',len(rows),mem,flush=True)
  raw=encode(dict(seed=seed,phases=out));require(len(raw)<500000,'final replay evidence cap');Path(f'final-{seed}.json').write_bytes(raw)
if __name__=='__main__':run()
