import json,time
from pathlib import Path
from large_world import create
from terminal_delta import TerminalDelta
from bench22 import mutations,aba,qproof,SEEDS
from snapshot_graph import reconstruct,h
from experiments.knowledge_core_unification.hkb.contract import encode,require
out=[]
for seed in SEEDS:
 source=json.loads(Path(f'world-{seed}.json').read_bytes());w=create(seed);replica=create(seed);b=w['body'];t=time.perf_counter_ns();n=TerminalDelta(b,w['scope']);boot=time.perf_counter_ns()-t;t=time.perf_counter_ns();recv=TerminalDelta(b,w['scope']);rboot=time.perf_counter_ns()-t;require(n.proof_snapshot==recv.proof_snapshot,'cold exact mismatch');ph=[]
 for name,ops in [('initial',())]+list(mutations(w))+[('graph_aba',None),('terminal_aba',None)]:
  delta=follow=None;un=rn=None
  if name.endswith('_aba'):ops=aba(w,replica,name)
  if ops:
   t=time.perf_counter_ns();delta=n.update(ops);un=time.perf_counter_ns()-t;t=time.perf_counter_ns();follow=recv.follow_current();rn=time.perf_counter_ns()-t;require(n.proof_snapshot==recv.proof_snapshot,'batched receiver snapshot mismatch');
   if not name.endswith('_aba'):replica['body'].write(ops)
  expected=next(p for p in source['phases'] if p['phase']==name);require(n.snapshot_sha==expected['snapshot_sha'],'final source snapshot digest mismatch');checks=0
  for q in w['queries']:
   g,r,c,m,ref=qproof(n,q);raw=reconstruct(n.proof_snapshot,ref);x=expected['rows'][q['index']];require(h(ref)==x['ref_sha'] and h(raw)==x['full_sha'],'final exact query proof mismatch');require(qproof(recv,q)[-1]==ref,'final receiver exact ref mismatch');checks+=1
  ph.append(dict(phase=name,replayed=checks,delta=delta,receiver=follow,sender_ns=un,receiver_ns=rn,memory=n.memory()));print(seed,name,checks,delta and (delta['refresh_terminals'],delta['reused_terminals'],delta['decoded_pages'],delta['fast_same_page_inventory']),rn/1e6 if rn else None,flush=True)
 out.append(dict(seed=seed,terminal_count=w['terminal_count'],bootstrap_ns=boot,receiver_bootstrap_ns=rboot,phases=ph))
Path('final-replay.json').write_bytes(encode(out))
