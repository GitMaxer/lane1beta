import json,time,statistics,tracemalloc
from pathlib import Path
import numpy as np
from large_world import create
from terminal_delta import TerminalDelta
from snapshot_graph import GraphSnapshot,reference,reconstruct,h
from deep import dp,wire,verify
from panel import PRED,TERM
from world import packet,EMPTY,random_field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,decode,require,LABELS
from experiments.knowledge_core_unification.hkb.body import _receipt
from factor import sha
SEEDS=(73101,73103,73109)

def prof(fn):t=time.perf_counter_ns();a=fn();return a,time.perf_counter_ns()-t

def mutations(w):
 tag=w['scope'];ctx=w['contexts'][0];b=w['body'];
 yield 'unrelated_graph',tuple(Write(packet(tag+'-unrelated',f'{tag}-unrelated-{g}',w['nodes'][0][0],PRED[0],w['nodes'][1][0],EMPTY,w['edgefield'],(tag+'-other',ctx,7)),None) for g in (0,1))
 p=w['termpins'][0,8,0];v=random_field(np.random.default_rng(w['seed']+123));ops=[]
 for pin in p:
  obj=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);obj['revision']=1;obj['after']={LABELS[i]:list(v) for i,l,v in v.rows};obj['after_levels']={LABELS[i]:l for i,l,v in v.rows};ops.append(Write(encode(obj),0))
 yield 'terminal_revision',tuple(ops)
 p=w['termpins'][0,6,1];yield 'terminal_weak',(Revoke(p[0]),)
 loc=(tag,w['contexts'][1],7);node=w['nodes'][8][2];target=w['targets'][8][3];v=w['fields'][1,8,2];yield 'terminal_conflict',tuple(Write(packet(tag+'-term-conflict',f'{tag}-term-conflict-{g}',node,TERM,target,EMPTY,v,loc),None) for g in (0,1))
 p=w['termpins'][1,4,3];yield 'terminal_revoke',tuple(Revoke(x) for x in p)

def aba(w,replica,kind):
 tag=w['scope'];loc=(tag,w['contexts'][1],7);term=kind=='terminal_aba';node=w['nodes'][8][4] if term else w['nodes'][0][0];dest=w['targets'][8][0] if term else w['nodes'][1][0];pred=TERM if term else PRED[3];field=w['fields'][1,8,4] if term else w['edgefield'];event=tag+'-'+kind;ops=tuple(Write(packet(event,f'{event}-{g}',node,pred,dest,EMPTY,field,loc),None) for g in (0,1));replica['body'].write(ops);pins=tuple(_receipt(p) for p,r in replica['body'].owner._active.values() if r.event==event);require(len(pins)==2,'missing replicated ABA pins');rev=tuple(Revoke(p) for p in pins);replica['body'].write(rev);return ops+rev

def qproof(s,q):
 g=s.query_graph(q);r,c,m=dp(g);ref=reference(s,q,g,r,c);return g,r,c,m,ref

def run(seed):
 w=create(seed);replica=create(seed);b=w['body'];old,old_boot=prof(lambda:GraphSnapshot(b,w['scope']));new,new_boot=prof(lambda:TerminalDelta(b,w['scope']));receiver,receiver_boot=prof(lambda:TerminalDelta(b,w['scope']));require(old.proof_snapshot==new.proof_snapshot==receiver.proof_snapshot,'initial exact terminal proof snapshot mismatch');initial=dict(old=old.memory(),new=new.memory(),old_bootstrap_ns=old_boot,new_bootstrap_ns=new_boot,receiver_bootstrap_ns=receiver_boot);phases=[];prior_ref=None;prior_q=None;mut=list(mutations(w));
 for name,ops in [('initial',())]+mut+[('graph_aba',None),('terminal_aba',None)]:
  delta=old_follow=recv_follow=None;un=on=rn=None
  if name.endswith('_aba'):ops=aba(w,replica,name)
  if ops:
   before=b._state();delta,un=prof(lambda:new.update(ops));old_follow,on=prof(old.follow_current);recv_follow,rn=prof(receiver.follow_current);require(old.proof_snapshot==new.proof_snapshot==receiver.proof_snapshot,'terminal delta/current receiver proof mismatch');require(delta['before']==before and delta['after']==b._state(),'state rebind mismatch');require(delta['refresh_terminals']==recv_follow['refresh_terminals'] and delta['reused_terminals']==recv_follow['reused_terminals'],'independent terminal reuse mismatch')
   if not name.endswith('_aba'):replica['body'].write(ops)
   if name=='unrelated_graph' or name.endswith('_aba'):require(before[1:]==b._state()[1:] and before[0]!=b._state()[0],'same M source-only epoch expected')
   else:require(before[1:]!=b._state()[1:],'terminal M generation change expected')
  # Independent full current receiver source and geometry checks each phase.
  fresh,full_boot=prof(lambda:GraphSnapshot(b,w['scope']));require(fresh.proof_snapshot==new.proof_snapshot,'full current source proof mismatch');rows=[];sample=None
  for q in w['queries']:
   (g,r,c,m,raw),new_ns=prof(lambda:qproof(new,q));(go,ro,co,mo,ref_old),old_ns=prof(lambda:qproof(old,q));(gr,rr,cr,mr,ref_rec),rec_ns=prof(lambda:qproof(receiver,q));require(r==ro==rr and raw==ref_old==ref_rec,'warm terminal delta proof mismatch');full=reconstruct(new.proof_snapshot,raw);require(full==wire(old,q,go,ro,co),'exact source full reconstruction');direct_ns=None;heaps=None
   if q['depth']==8 and q['kind']=='both_contexts':
    z,direct_ns=prof(lambda:verify(b,w['scope'],q,full));require(z==r,'strong direct flat/M proof mismatch');heaps={}
    for tag,obj in [('old',old),('delta',new),('receiver',receiver)]:
     tracemalloc.start();f=qproof(obj,q)[-1];_,heaps[tag]=tracemalloc.get_traced_memory();tracemalloc.stop();require(f==raw,'traced exact proof mismatch')
    sample=(q,raw,full)
   rows.append(dict(index=q['index'],kind=q['kind'],depth=q['depth'],status=r['status'],count=r['count'],full_sha=h(full),ref_sha=h(raw),ref_bytes=len(raw),full_bytes=len(full),old_query_ns=old_ns,new_query_ns=new_ns,receiver_query_ns=rec_ns,direct_no_cache_ns=direct_ns,heap=heaps))
  require(sample is not None,'missing sample');prior_q,prior_ref,full=sample;Path(f'ref-{seed}-{name}.json').write_bytes(prior_ref);phase=dict(phase=name,state=b._state(),delta=delta,old_follow=old_follow,receiver_follow=recv_follow,sender_update_ns=un,old_follow_ns=on,receiver_follow_ns=rn,full_current_bootstrap_ns=full_boot,old_memory=old.memory(),new_memory=new.memory(),receiver_memory=receiver.memory(),snapshot_sha=new.snapshot_sha,full_batch_bytes=sum(r['full_bytes'] for r in rows),ref_batch_bytes=sum(r['ref_bytes'] for r in rows),rows=rows);phases.append(phase);print(seed,name,delta and (delta['refresh_edges'],delta['refresh_terminals'],delta['reused_terminals'],delta['changed_pages']),old_follow and old_follow['refresh_terminals'],on/1e6 if on else None,rn/1e6 if rn else None,full_boot/1e6,flush=True)
 out=dict(seed=seed,width=w['width'],terminal_count=w['terminal_count'],initial=initial,phases=phases);raw=encode(out);require(len(raw)<500000,'per-world summary cap');Path(f'world-{seed}.json').write_bytes(raw);return out
if __name__=='__main__':Path('summary.json').write_bytes(encode([run(seed) for seed in SEEDS]))
