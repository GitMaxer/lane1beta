import json,time,tracemalloc,statistics
from pathlib import Path
from hashlib import sha256
import numpy as np
from variant_world import create
from panel import PRED,TERM
from world import packet,EMPTY,random_field
from deep import Index,graph,dp,enumerate_paths,wire,verify
from snapshot_graph import GraphSnapshot,Receiver,reference,reconstruct,history_check,direct_roster,h
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,decode,require,LABELS
from experiments.knowledge_core_unification.hkb.body import _receipt
from factor import sha
SEEDS=(72101,72103,72109)

def prof(fn):t=time.perf_counter_ns();a=fn();return a,time.perf_counter_ns()-t

def mutations(w):
 tag=w['scope'];ctx=w['contexts'][0];loc=(tag,ctx,7);body=w['body'];
 yield 'unrelated_scope',tuple(Write(packet(tag+'-unrelated',f'{tag}-unrelated-{g}',w['nodes'][0][0],PRED[0],w['nodes'][1][0],EMPTY,w['edgefield'],(tag+'-other',ctx,7)),None) for g in (0,1))
 p=w['edgepins'][0,0,0,0];yield 'weak_edge',(Revoke(p[0]),)
 p=w['edgepins'][0,0,0,1];yield 'missing_edge',tuple(Revoke(x) for x in p)
 node=w['links'][0,0,0,2];j=w['nodes'][1].index(node);p=w['edgepins'][0,1,j,2];yield 'cyclic_edge',tuple(Revoke(x) for x in p)+tuple(Write(packet(tag+'-cycle',f'{tag}-cycle-{g}',node,PRED[2],w['nodes'][0][0],EMPTY,w['edgefield'],loc),None) for g in (0,1))
 loc=(tag,w['contexts'][1],7);old=w['links'][1,0,0,0];dest=next(x for x in w['nodes'][1] if x!=old);yield 'conflict_edge',tuple(Write(packet(tag+'-conflict',f'{tag}-conflict-{g}',w['nodes'][0][0],PRED[0],dest,EMPTY,w['edgefield'],loc),None) for g in (0,1))
 # Actual terminal source CAS changes M generation/directory independent of graph
 # edge proofs; both source witnesses revised, new paired geometry required.
 p=w['termpins'][1,8,2];v=random_field(np.random.default_rng(w['seed']+123));ops=[]
 for pin in p:
  obj=next(decode(raw) for op,raw in reversed(body.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);obj['revision']=1;obj['after']={LABELS[i]:list(v) for i,l,v in v.rows};obj['after_levels']={LABELS[i]:l for i,l,v in v.rows};ops.append(Write(encode(obj),0))
 yield 'terminal_geometry_revision',tuple(ops)

def stale(fn):
 try:fn()
 except (ValueError,TypeError,KeyError,AttributeError,IndexError):return True
 raise AssertionError('stale proof accepted')

def stateproof(snap,q):
 g=snap.query_graph(q);r,c,m=dp(g);return g,r,c,m,reference(snap,q,g,r,c)

def run(seed):
 w=create(seed);replica=create(seed);body=w['body'];snap,boot=prof(lambda:GraphSnapshot(body,w['scope']));receiver,receiver_boot=prof(lambda:Receiver(body,w['scope'],snap.proof_snapshot));initial_memory=snap.memory();phases=[];old_ref=None;old_full=None;old_q=None;first=body._state();mut=list(mutations(w));
 # Mutation helper yields actual source operations based on initial journal; all
 # terminal CAS source pins unchanged by earlier graph-only operations.
 for name,ops in [('initial',())]+mut+[('same_cas_aba',None)]:
  delta=None;follow=None;update_ns=None;follow_ns=None
  if name=='same_cas_aba':
   loc=(w['scope'],w['contexts'][1],7);tag=w['scope'];v=w['edgefield'];node=w['nodes'][0][0];dest=w['nodes'][1][0];write=tuple(Write(packet(tag+'-atomic-aba',f'{tag}-atomic-aba-{g}',node,PRED[3],dest,EMPTY,v,loc),None) for g in (0,1));replica['body'].write(write);pins=tuple(_receipt(p) for p,r in replica['body'].owner._active.values() if r.event.endswith('-atomic-aba'));require(len(pins)==2,'missing replicated ABA pins');ops=write+tuple(Revoke(p) for p in pins)
  if ops:
   before=body._state();delta,update_ns=prof(lambda:snap.update(ops));require(stale(lambda:receiver.verify(old_q,old_ref)),'old reference accepted after source advance');follow,follow_ns=prof(lambda:receiver.advance(snap.proof_snapshot));require(receiver.index.proof_snapshot==snap.proof_snapshot and follow['affected']==delta['affected'],'independent receiver closure mismatch');require(stale(lambda:receiver.verify(old_q,old_ref)),'old ref accepted after re-issue');
   if name!='same_cas_aba':replica['body'].write(ops)
   if name=='terminal_geometry_revision':require(before[1:]!=body._state()[1:] and delta['refresh_terminals']==len(snap.terminals),'M geometry refresh not complete')
   else:require(before[1:]==body._state()[1:] and body._state()[0]>before[0],'source-only update expected')
  ix,old_boot=prof(lambda:Index(body,w['scope']));rows=[];refs=[];fulls=[];hist=None
  for q in w['queries']:
   g,graph_ns=prof(lambda:graph(ix,q));(a,c,m),old_dp_ns=prof(lambda:dp(g));raw,old_wire_ns=prof(lambda:wire(ix,q,g,a,c));(gg,z,cc,mm,ref),new_ns=prof(lambda:stateproof(snap,q));require(a==z and raw==reconstruct(snap.proof_snapshot,ref),'incremental exact full proof mismatch');vr,verify_ns=prof(lambda:receiver.verify(q,ref));require(vr==a,'independent warm receiver mismatch');enum,_=enumerate_paths(gg,False,emit_paths=False);bound,_=enumerate_paths(gg,True,emit_paths=False);require(enum==bound==a,'exact count control mismatch');full_no_cache=None;history_ns=None;heap=None
   if q['depth']==8 and (q['kind']=='both_contexts' or (q['kind']=='unique' and q['contexts']==(w['contexts'][0],))):
    z2,full_no_cache=prof(lambda:verify(body,w['scope'],q,raw));require(z2==a,'full independent verify mismatch')
    def history_verify():
     x=history_check(body,w['scope']);return x,verify(body,w['scope'],q,raw)
    (hist,z3),history_ns=prof(history_verify);require(z3==a,'full history exact verify mismatch')
    if q['kind']=='both_contexts':
     heap={}
     for m,fn in [('old_warm',lambda:wire(ix,q,graph(ix,q),a,c)),('snapshot_warm',lambda:stateproof(snap,q)[-1]),('receiver_warm',lambda:receiver.verify(q,ref))]:
      tracemalloc.start();f=fn();_,heap[m]=tracemalloc.get_traced_memory();tracemalloc.stop()
     old_ref=ref;old_full=raw;old_q=q
   refs.append(len(ref));fulls.append(len(raw));rows.append(dict(index=q['index'],kind=q['kind'],depth=q['depth'],status=a['status'],count=a['count'],path=a['path'],full_sha=h(raw),ref_sha=h(ref),full_bytes=len(raw),ref_bytes=len(ref),old_graph_ns=graph_ns,old_dp_ns=old_dp_ns,old_wire_ns=old_wire_ns,new_query_ns=new_ns,receiver_verify_ns=verify_ns,full_no_cache_ns=full_no_cache,history_no_cache_ns=history_ns,heap=heap,source_proofs=len(g['sources']),states=mm['states'],edges=mm['ops']))
  require(old_ref is not None,'missing sample reference');st=body._state();phase=dict(phase=name,state=st,update=delta,receiver_follow=follow,update_ns=update_ns,receiver_follow_ns=follow_ns,old_lazy_bootstrap_ns=old_boot,old_source_reads=ix.reads,old_terminal_reads=ix.terminal_reads,new_source_reads=snap.reads,new_terminal_reads=snap.terminal_reads,new_memory=snap.memory(),receiver_memory=receiver.index.memory(),proof_snapshot_sha=snap.snapshot_sha,full_batch_bytes=sum(fulls),reference_batch_bytes=sum(refs),snapshot_plus_refs_bytes=len(snap.proof_snapshot)+sum(refs),history_sample=hist,rows=rows);phases.append(phase);print(seed,name,delta and (delta['affected'],delta['refresh_edges'],delta['refresh_terminals']),round(statistics.median(r['new_query_ns']/1e6 for r in rows),3),round(statistics.median((r['old_graph_ns']+r['old_dp_ns']+r['old_wire_ns'])/1e6 for r in rows),3),phase['full_batch_bytes'],phase['snapshot_plus_refs_bytes'],flush=True)
  # Compact sample ref per phase; full source proof snapshot reconstructible via
  # deterministic source fixture and exact state/receipt hashes, no raw duplication.
  Path(f'ref-{seed}-{name}.json').write_bytes(old_ref)
 result=dict(seed=seed,width=w['width'],cold_bootstrap_ns=boot,receiver_cold_bootstrap_ns=receiver_boot,initial_memory=initial_memory,phases=phases);raw=encode(result);require(len(raw)<500000,'per-world summary cap');Path(f'world-{seed}.json').write_bytes(raw);return result
if __name__=='__main__':Path('summary.json').write_bytes(encode([run(seed) for seed in SEEDS]))
