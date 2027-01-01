import time,tracemalloc,json
from pathlib import Path
from panel import create,SEEDS,mutations
from deep import Index,graph,dp,enumerate_paths,wire,verify
from experiments.knowledge_core_unification.hkb.contract import encode,require
from hashlib import sha256
out=[]
for seed in SEEDS:
 w=create(seed);b=w['body'];old=json.loads(Path(f'world-{seed}.json').read_bytes());phase_out=[]
 for name,ops in [('initial',())]+list(mutations(w)):
  if ops:b.write(ops)
  ix=Index(b,w['scope']);source=next(p for p in old['phases'] if p['phase']==name);checks=[]
  for q in w['queries']:
   # Replay all original exact proof digests with hardened bounds; count-only
   # strong baseline on deepest branching and impossible-cue queries.
   g=graph(ix,q);r,c,_=dp(g);raw=wire(ix,q,g,r,c);expect=source['rows'][q['index']];require(sha256(raw).hexdigest()==expect['proof_sha'],'hardened proof replay mismatch')
   if q['depth']!=8 or q['kind'] not in ('all_four','both_contexts','unknown_terminal'):continue
   rr={}
   for n,fn in [('dp',lambda:dp(g)),('enumeration_count',lambda:enumerate_paths(g,False,emit_paths=False)),('bound_count',lambda:enumerate_paths(g,True,emit_paths=False))]:
    start=time.perf_counter_ns();a=fn();ns=time.perf_counter_ns()-start;require(a[0]==r,'count-only decision mismatch');rr[n]=dict(ns=ns)
   checks.append(dict(index=q['index'],kind=q['kind'],count=r['count'],status=r['status'],times=rr))
  phase_out.append(dict(phase=name,replayed=len(w['queries']),count_checks=checks));print(seed,name,len(checks),flush=True)
 out.append(dict(seed=seed,phases=phase_out))
Path('count-control.json').write_bytes(encode(out))
# Independent cold full source verification including graph preflight/proof encoding.
w=create(71117);b=w['body'];q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='both_contexts');ix=Index(b,w['scope']);g=graph(ix,q);r,c,_=dp(g);raw=wire(ix,q,g,r,c);tracemalloc.start();t=time.perf_counter_ns();v=verify(b,w['scope'],q,raw);ns=time.perf_counter_ns()-t;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();require(v==r,'cold verify result');Path('cold-verify.json').write_bytes(encode(dict(seed=w['seed'],depth=8,wire_bytes=len(raw),verify_traced_ns=ns,peak_heap=peak,status=r['status'],count=r['count'])))
