import json,time,sys
from pathlib import Path
from bench23 import SEEDS,mutations,aba,qproof,stale
from sole_world import create
from sole_deep import SoleSnapshot
from snapshot_graph import reconstruct,h
from experiments.knowledge_core_unification.hkb.contract import encode,require
out=[];chosen=tuple(map(int,sys.argv[1:])) or SEEDS
for seed in chosen:
 for mode in ('compact','persistent'):
  old=json.loads(Path(f'world-{seed}-{mode}.json').read_bytes());w=create(seed,mode);b=w['body'];t=time.perf_counter_ns();n=SoleSnapshot(b,w['scope'],True);boot=time.perf_counter_ns()-t;t=time.perf_counter_ns();group=SoleSnapshot(b,w['scope'],False,True);gboot=time.perf_counter_ns()-t;recv=SoleSnapshot(b,w['scope'],True);require(n.proof_snapshot==group.proof_snapshot==recv.proof_snapshot,'initial exact grouped baseline mismatch');qs=[q for q in w['queries'] if q['contexts']==(w['contexts'][0],) and q['kind'] in ('unique','two_parallel_same_endpoint','all_four')]+[q for q in w['queries'] if q['depth']==8 and q['kind']=='unique' and q['contexts']==(w['contexts'][1],)]+[q for q in w['queries'] if q['depth']==8 and q['kind'] in ('both_contexts','unknown_terminal') and q['contexts']!=(w['contexts'][1],)];ph=[]
  for name,ops in [('initial',())]+list(mutations(w))+[('same_cas_aba',None)]:
   delta=gf=rf=None;un=gn=rn=None
   if name=='same_cas_aba':ops=aba(w)
   if ops:
    t=time.perf_counter_ns()
    if name=='hard_cap_source':
     generous=b.gate.combined_budget;b.gate.combined_budget=b.gate.allocation()['combined'];p=n.update(ops);require(p['status']=='source_committed_memory_pending','hard cap not pending');delta=n.resume(generous)
    else:delta=n.update(ops)
    un=time.perf_counter_ns()-t;t=time.perf_counter_ns();gf=group.follow_current();gn=time.perf_counter_ns()-t;t=time.perf_counter_ns();rf=recv.follow_current();rn=time.perf_counter_ns()-t;require(n.proof_snapshot==group.proof_snapshot==recv.proof_snapshot,'grouped full source proof mismatch')
   expected=next(p for p in old['phases'] if p['name']==name);require(n.snapshot_sha==expected['snapshot_sha'],'exact source snapshot replay mismatch');checks=0
   for q,z in zip(qs,expected['rows']):
    r,ref=qproof(n,q);require(h(ref)==z['ref_sha'] and h(reconstruct(n.proof_snapshot,ref))==z['full_sha'],'final source proof replay mismatch');require(qproof(group,q)[-1]==ref and qproof(recv,q)[-1]==ref,'grouped exact control mismatch');checks+=1
   ph.append(dict(phase=name,replayed=checks,delta=delta,group_full=gf,receiver=rf,sender_ns=un,group_full_ns=gn,receiver_ns=rn,delta_memory=n.memory(),group_memory=group.memory()));print(seed,mode,name,checks,gf and (gf['refresh_terminals'],gf['decoded_pages']),rf and (rf['refresh_terminals'],rf['reused_terminals'],rf['decoded_pages']),gn/1e6 if gn else None,rn/1e6 if rn else None,flush=True)
  out.append(dict(seed=seed,mode=mode,terminal_count=w['terminal_count'],bootstrap_ns=boot,group_bootstrap_ns=gboot,phases=ph))
Path('final-replay.json' if not sys.argv[1:] else 'group-'+str(chosen[0])+'.json').write_bytes(encode(out))
