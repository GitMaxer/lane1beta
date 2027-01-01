import json,time,statistics,tracemalloc
from pathlib import Path
from hashlib import sha256
from sole_world import create
from sole_deep import SoleSnapshot,SoleIndex,SoleSurface
from snapshot_graph import GraphSnapshot,reference,reconstruct,h
from deep import Index,graph,dp,wire
from bench22 import mutations as mutation_terminal
from panel import PRED,TERM
from world import packet,EMPTY
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.superposition import _probe,Memory
from experiments.knowledge_core_unification.purple_compact_sole_jan01.carrier import CompactM
from factor import sha
SEEDS=(74101,74103,74109);MODES=('raw','flat','compact','persistent')

def prof(fn):t=time.perf_counter_ns();a=fn();return a,time.perf_counter_ns()-t

def stale(fn):
 try:fn()
 except (ValueError,TypeError,KeyError,AttributeError,IndexError):return True
 raise AssertionError('stale or pending proof accepted')

def aba(w):
 # Actual deterministic source receipt replication only: unguarded source-only
 # test replica, never another numeric M or source authority in the benchmark arm.
 body=w['body'].owner;replica=KnowledgeBody.loads(body.dumps());tag=w['scope'];ctx=w['contexts'][1];event=tag+'-sole-aba';node=w['nodes'][0][0];target=w['nodes'][1][0];ops=tuple(Write(packet(event,f'{event}-{g}',node,PRED[3],target,EMPTY,w['edgefield'],(tag,ctx,7)),None) for g in (0,1));pins=[]
 for op in ops:pins.append(replica.write(op.packet,expected_prior=None).receipt)
 del replica;return ops+tuple(Revoke(p) for p in pins)

def mutations(w):
 tag=w['scope'];ctx=w['contexts'][0];node=w['nodes'][0][0];target=w['nodes'][1][0];yield 'hard_cap_source',tuple(Write(packet(tag+'-pending',f'{tag}-pending-{g}',node,PRED[0],target,EMPTY,w['edgefield'],(tag+'-pending-scope',ctx,7)),None) for g in (0,1))
 yield from mutation_terminal(w)
 # Actual hidden competing graph path relation, not a supplied query roster.
 ctx=w['contexts'][1];old=w['links'][1,0,0,0];alt=next(v for v in w['nodes'][1] if v!=old);yield 'hidden_graph_path',tuple(Write(packet(tag+'-hidden-path',f'{tag}-hidden-path-{g}',node,PRED[0],alt,EMPTY,w['edgefield'],(tag,ctx,7)),None) for g in (0,1))

def qproof(s,q):
 g=s.query_graph(q);r,c,m=dp(g);ref=reference(s,q,g,r,c);return r,ref

def run(seed,mode):
 t=time.perf_counter_ns();w=create(seed,mode);carrier_boot=time.perf_counter_ns()-t;b=w['body'];owner=b.owner;sole=mode!='raw';require((type(b.gate.issued.memory)is CompactM if sole else type(b.gate.issued.memory)is Memory),'unexpected numeric carrier type');t=time.perf_counter_ns();new=SoleSnapshot(b,w['scope'],True) if sole else GraphSnapshot(b,w['scope']);new_boot=time.perf_counter_ns()-t;old,old_boot=prof(lambda:SoleSnapshot(b,w['scope'],False) if sole else GraphSnapshot(b,w['scope']));recv,recv_boot=prof(lambda:SoleSnapshot(b,w['scope'],True) if sole else GraphSnapshot(b,w['scope']));require(new.proof_snapshot==old.proof_snapshot==recv.proof_snapshot,'initial within-carrier proof mismatch');initial=dict(carrier_boot_ns=carrier_boot,new_boot_ns=new_boot,old_boot_ns=old_boot,receiver_boot_ns=recv_boot,new_memory=new.memory(),old_memory=old.memory(),numeric_type=type(b.gate.issued.memory).__name__,carrier_kind=mode);phases=[]
 # Twelve held requests per phase: all depths, typed alternatives, unique and substantial branching.
 qs=[q for q in w['queries'] if q['contexts']==(w['contexts'][0],) and q['kind'] in ('unique','two_parallel_same_endpoint','all_four')]+[q for q in w['queries'] if q['depth']==8 and q['kind']=='unique' and q['contexts']==(w['contexts'][1],)]+[q for q in w['queries'] if q['depth']==8 and q['kind'] in ('both_contexts','unknown_terminal') and q['contexts']!=(w['contexts'][1],)];require(len(qs)==12,'query panel mismatch');first=b._state();mut=list(mutations(w));
 for name,ops in [('initial',())]+mut+[('same_cas_aba',None)]:
  delta=old_follow=recv_follow=None;un=on=rn=None;pending=None
  if name=='same_cas_aba':ops=aba(w)
  if ops:
   before=b._state()
   if name=='hard_cap_source' and sole:
    generous=b.gate.combined_budget;cap=b.gate.allocation()['combined'];b.gate.combined_budget=cap;ret,un=prof(lambda:new.update(ops));require(ret['status']=='source_committed_memory_pending','hard cap unexpectedly admitted');require(b._state()[1] is None,'retired numeric carrier still current');qkey=(w['scope'],w['contexts'][0],7,TERM,'item',w['nodes'][8][0],'value');read=b.read(_probe(qkey).wire());require(read.geometry['status']=='pending_memory','pending read authority');require(stale(new.current) and stale(old.follow_current),'pending stale proof accepted');delta,rs=prof(lambda:new.resume(generous));pending=dict(initial_cap=cap,commit_status=ret['status'],pending_geometry=read.geometry['status'],resume_status=delta['status'],resume_ns=rs);un+=rs
   else:delta,un=prof(lambda:new.update(ops))
   old_follow,on=prof(old.follow_current);recv_follow,rn=prof(recv.follow_current);require(new.proof_snapshot==old.proof_snapshot==recv.proof_snapshot,'within-carrier terminal delta mismatch');require(b._state()[0]>before[0],'source epoch did not advance')
   if name in ('unrelated_graph','hard_cap_source','hidden_graph_path','same_cas_aba'):require(before[1:]==b._state()[1:],'graph-only M changed')
  rows=[];sample=None
  for q in qs:
   (r,ref),qn=prof(lambda:qproof(new,q));(a,ro),oldn=prof(lambda:qproof(old,q));(c,rr),rnq=prof(lambda:qproof(recv,q));require(r==a==c and ref==ro==rr,'within-carrier exact warm proof mismatch');raw=reconstruct(new.proof_snapshot,ref);direct_ms=None;heap=None
   if q['kind']=='both_contexts':
    def direct():
     ix=SoleIndex(b,w['scope']) if sole else Index(b,w['scope']);g=graph(ix,q);z,counts,_=dp(g);return z,wire(ix,q,g,z,counts)
    (z,fullraw),direct_ms=prof(direct);require(z==r and fullraw==raw,'independent current source proof mismatch');sample=ref
    if name in ('initial','terminal_revision','same_cas_aba'):
     heap={}
     for m,s in [('delta',new),('full',old)]:tracemalloc.start();d,p=qproof(s,q);_,heap[m]=tracemalloc.get_traced_memory();tracemalloc.stop();require(p==ref,'traced proof mismatch')
   rows.append(dict(index=q['index'],kind=q['kind'],depth=q['depth'],status=r['status'],count=r['count'],path=r['path'],full_sha=h(raw),ref_sha=h(ref),full_bytes=len(raw),ref_bytes=len(ref),new_query_ns=qn,old_query_ns=oldn,receiver_query_ns=rnq,direct_verify_ns=direct_ms,heap=heap))
  require(sample is not None,'sample missing');Path(f'ref-{seed}-{mode}-{name}.json').write_bytes(sample);phase=dict(name=name,state=b._state(),journal_sha=h(owner.dumps()),delta=delta,old_follow=old_follow,receiver_follow=recv_follow,pending=pending,new_update_ns=un,old_follow_ns=on,receiver_follow_ns=rn,new_memory=new.memory(),old_memory=old.memory(),snapshot_sha=new.snapshot_sha,rows=rows);phases.append(phase);print(seed,mode,name,delta and (delta.get('refresh_terminals'),delta.get('reused_terminals'),delta.get('decoded_pages')),on/1e6 if on else None,rn/1e6 if rn else None,flush=True)
 out=dict(seed=seed,terminal_count=w['terminal_count'],mode=mode,initial=initial,phases=phases);raw=encode(out);require(len(raw)<500000,'per-arm evidence cap');Path(f'world-{seed}-{mode}.json').write_bytes(raw);return out
if __name__=='__main__':
 allrows=[]
 for seed in SEEDS:
  arms=[run(seed,mode) for mode in MODES]
  for p0,*rest in zip(*(a['phases'] for a in arms),strict=True):
   for p in rest:
    require(p['journal_sha']==p0['journal_sha'] and p['state'][0]==p0['state'][0],'cross carrier source journal mismatch');require([(z['status'],z['count'],z['path']) for z in p['rows']]==[(z['status'],z['count'],z['path']) for z in p0['rows']],'cross carrier candidate semantics mismatch')
  for a,b in zip(arms[2]['phases'],arms[3]['phases']):require(a['state']==b['state'] and [r['full_sha'] for r in a['rows']]==[r['full_sha'] for r in b['rows']],'stock vs persistent identical compact carrier proof mismatch')
  allrows.extend(arms)
 Path('summary.json').write_bytes(encode(allrows))
