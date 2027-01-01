import json,time,sys
from pathlib import Path
from source29 import *
from carrier29 import *
from public29 import *
from search27 import panel,adjudicate
from bench29 import theta,prof,memory,MODES
from fixture27 import target_key
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.contract import encode,require

def run(seed,mode,t):
 original={p['phase']:p for part in (0,1) for p in json.loads(Path(f'world-{seed}-{mode}-{part}.json').read_bytes())['phases']}
 w=build(seed,mode);a=CarrierAdapter(w,t);public=FactorPublic(a);follower=CarrierAdapter(w,t);fpub=FactorPublic(follower);queries={q['kind']:q for q in panel(w)};rows=[]
 def sequence():
  yield 'initial',()
  yield from mutations(w)
 for phase,ops in sequence():
  sync=fsync=None;up=fo=None;pending=False
  if ops:
   n=len(w['body'].owner._journal)
   if phase=='new_combo' and mode!='raw':
    g=w['body'].gate;generous=g.combined_budget;g.combined_budget=g.allocation()['combined'];change=w['body'].write(ops);require(change.status=='source_committed_memory_pending','external actual cap did not pending')
    q=FactorCue.from_panel(queries['missing_mix'],w['width']);actual=public.propose_factor(q);require(json.loads(actual.wire())==original[phase]['pending']['factor_frame'],'external pending public frame differs')
    c,pred,o=w['future']['combo'];packet=_probe(target_key(w['tag'],c,pred,o)).wire();read=public.read(packet);require(json.loads(read.wire())==original[phase]['pending']['source_read'],'actual external pending source ReadFrame differs')
    require(public.sync_after_external()['status']=='pending_memory' and fpub.sync_after_external()['status']=='pending_memory','pending external sync not refusal')
    change=w['body'].resume(budget=generous);require(change.status=='source_and_memory_current','external source resume failed');pending=True
   else:
    change=w['body'].write(ops);require(change.status=='source_and_memory_current','external source commit unexpectedly pending')
   actual_n=len(w['body'].owner._journal);require(actual_n==n+len(ops),'unexpected source journal replay count')
   sync,up=prof(lambda:public.sync_after_external());fsync,fo=prof(lambda:fpub.sync_after_external());require(sync['status']==fsync['status']=='current' and not sync['source_replayed'] and not fsync['source_replayed'],'external current derived sync failed')
   require(public.sync_after_external()['status']=='already_current' and fpub.sync_after_external()['status']=='already_current' and len(w['body'].owner._journal)==actual_n,'derived sync replayed source')
  full,full_ns=prof(lambda:CarrierAdapter(w,t));recv=FactorPublic(full);require(a.manifest_sha==full.manifest_sha==follower.manifest_sha==original[phase]['manifest_sha'],'external sync source manifest differs')
  rr=[]
  for z in original[phase]['queries']:
   q=FactorCue.from_panel(queries[z['kind']],w['width']);f,ns=prof(lambda:public.propose_factor(q));require(sha256(f.wire()).hexdigest()==z['frame_sha'],'optimized current public frame hash differs')
   received=recv.propose_factor(q);require(f.wire()==received.wire(),'optimized independent current public source frame differs')
   p=prepare(a,q);rank=dense(p);reference=adjudicate(p,q.internal(),rank);require((f.status,f.winning_product,f.candidate)==(reference['status'],reference['winning_product'],reference['candidate']),'optimized admission differs from original policy')
   rr.append(dict(kind=z['kind'],sha=sha256(f.wire()).hexdigest(),status=f.status,public_ns=ns,prior_public_ns=z['public_ns']))
  rows.append(dict(phase=phase,state=a.state,source_roster_sha=a.source_roster_sha,manifest_sha=a.manifest_sha,sync=sync,follower_sync=fsync,sync_ns=up,follower_ns=fo,pending=pending,source_replayed=False,full_ns=full_ns,rows=rr));print(seed,mode,phase,'exact external sync replay',len(rr),flush=True)
 raw=encode(dict(seed=seed,mode=mode,phases=rows));require(len(raw)<500000,'final replay evidence cap');Path(f'final-{seed}-{mode}.json').write_bytes(raw)
if __name__=='__main__':
 t=theta()
 seeds=tuple(map(int,sys.argv[1:])) or SIZES
 for seed in seeds:
  for mode in MODES:run(seed,mode,t)
