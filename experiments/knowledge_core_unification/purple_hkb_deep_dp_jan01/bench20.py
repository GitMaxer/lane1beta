import json,time,tracemalloc,statistics
from pathlib import Path
from hashlib import sha256
from panel import create,mutations,SEEDS
from deep import Index,graph,dp,enumerate_paths,wire,verify
from experiments.knowledge_core_unification.hkb.contract import encode,require
from factor import sha

def prof(fn):t=time.perf_counter_ns();a=fn();return a,time.perf_counter_ns()-t

def run(seed):
 w=create(seed);body=w['body'];first=body._state();phases=[]
 for name,ops in [('initial',())]+list(mutations(w)):
  change=None if not ops else body.write(ops);st=body._state();require(st[1:]==first[1:],'graph-only mutation changed endpoint memory');ix,bootstrap=prof(lambda:Index(body,w['scope']));rows=[];selected_raw=None
  for q in w['queries']:
   g,graph_ns=prof(lambda:graph(ix,q));(a,counts,metrics),dp_ns=prof(lambda:dp(g));(b,be),enum_ns=prof(lambda:enumerate_paths(g,False));(c,ce),bound_ns=prof(lambda:enumerate_paths(g,True));require(a==b==c,('algorithm mismatch',seed,name,q['index'],a,b,c));raw,wire_ns=prof(lambda:wire(ix,q,g,a,counts));source_bytes=len(encode([g['sources'][i] for i in sorted(g['sources'])]));
   # Explicit compact DP proof wire vs strong streaming path list of compact
   # root/edge IDs, with one shared exact source proof table in both.
   proof_verified=None;verify_ns=None;heaps=None
   if q['kind']=='both_contexts' and q['depth']==8 or (q['kind']=='unique' and q['depth']==8 and q['contexts']==(w['contexts'][0],)):
    r,verify_ns=prof(lambda:verify(body,w['scope'],q,raw));require(r==a,'independent current proof mismatch');proof_verified=True
    if q['kind']=='both_contexts':
     heaps={}
     for m,fn in [('dp',lambda:dp(g)),('enumeration',lambda:enumerate_paths(g,False)),('bound',lambda:enumerate_paths(g,True))]:
      tracemalloc.start();rr=fn();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();require(rr[0]==a,'traced decision mismatch');heaps[m]=peak
     selected_raw=raw
   rows.append(dict(index=q['index'],kind=q['kind'],depth=q['depth'],contexts=q['contexts'],query_sha=sha((q['depth'],q['contexts'],q['start'],q['schedule'],q['cue'].rows)),status=a['status'],count=a['count'],path=a['path'],dp=metrics,enumeration=be,bound=ce,states=sum(map(len,g['layers'])),proof_count=len(g['sources']),edge_count=sum(map(len,g['trans'].values())),unresolved=len(g['unresolved']),cycles=len(g['cycles']),source_reads=ix.reads,terminal_reads=ix.terminal_reads,ancestor_count=g['ancestor_count'],proof_sha=sha256(raw).hexdigest(),dp_wire_bytes=len(raw),source_proof_bytes=source_bytes,enum_list_bytes=be['path_list_bytes'],enum_source_plus_list_bytes=source_bytes+be['path_list_bytes'],graph_ns=graph_ns,dp_ns=dp_ns,enumeration_ns=enum_ns,bound_ns=bound_ns,wire_ns=wire_ns,verify_ns=verify_ns,proof_verified=proof_verified,heaps=heaps))
  p=dict(phase=name,state=st,mutation=None if change is None else dict(status=change.status,operations=change.operations,changed_addresses=change.changed_addresses),bootstrap_ns=bootstrap,source_reads=ix.reads,terminal_reads=ix.terminal_reads,rows=rows);phases.append(p);require(selected_raw is not None,'missing deep proof sample');Path(f'proof-{seed}-{name}.json').write_bytes(selected_raw);print(seed,name, {s:sum(r['status']==s for r in rows) for s in sorted(set(r['status'] for r in rows))},max(r['count'] for r in rows),flush=True)
  if name!='initial':require(st[0]>phases[-2]['state'][0],'source epoch did not advance')
 out=dict(seed=seed,width=w['width'],phases=phases);raw=encode(out);require(len(raw)<500000,'per-world summary cap');Path(f'world-{seed}.json').write_bytes(raw);return out
if __name__=='__main__':
 out=[run(s) for s in SEEDS];Path('summary.json').write_bytes(encode(out))
