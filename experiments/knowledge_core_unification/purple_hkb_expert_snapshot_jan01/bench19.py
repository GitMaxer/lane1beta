import json,time,tracemalloc,statistics
from pathlib import Path
from snapshot import Sender,Receiver,reconstruct,pin_table_pack,pin_table_unpack,build_delta,apply_delta,h
from matrix import MatrixDirectory,safe_matrix
from compact import CompactCapability
from lineage import query
from bench18 import expand
from bench17 import lock
from panel import create,SPLITS
from scaled_world import create as held_create
from world import packet,EMPTY,random_field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,decode,require,LABELS
from experiments.knowledge_core_unification.hkb.body import _receipt
import numpy as np
TRIALS=(70101,70103,70109)

def prof(fn):t=time.perf_counter_ns();a=fn();return a,time.perf_counter_ns()-t

def full_issue(cap,d,row):
 out,diag=safe_matrix(cap,d,row,'sort');return encode(out)
def full_receive(cap,recv,row,raw):
 recv.current();actual=full_issue(cap,recv.directory,row);require(actual==raw,'full exact receiver mismatch');recv.current();return actual

def actual_direct(cap,body,reg,row,raw):
 a=query(body,reg,reg[0],7,('content','content2'),row,cap.policy,cap.validity());cap.current();require(encode(a)==raw,'full direct source mismatch');return a

def stale(fn):
 try:fn()
 except (ValueError,TypeError,KeyError,AttributeError,IndexError):return True
 raise AssertionError('stale or forged request accepted')

def run(seed,cap):
 w=held_create(seed,'held');body=w['interface'];reg=w['registry'];d=MatrixDirectory(body,reg,reg[0],7,('content','content2'));previous=4;rows=[]
 for f in ('context','role'):
  for kind in ('clean','noisy','partial','mixed','unknown'):rows.extend([r for r in w['rows'] if r['factor']==f and r['domain']=='old' and r['kind']==kind][:2])
 rows.extend([r for r in w['rows'] if r['kind']=='cross_expert_splice' and r['domain']=='old'][:2]);phases=[]
 for size in (32,64,128):
  delta=expand(w,d,previous,size);previous=size;require(all(len(b.ids)==size for b in d.blocks.values()),'actual roster count');sender,snap_ns=prof(lambda:Sender(d,cap));recv,verify_ns=prof(lambda:Receiver(body,reg,reg[0],7,('content','content2'),cap,sender.snapshot));times={n:[] for n in ('full_issue','full_receive','pin_issue','pin_receive','ref_issue','ref_receive','direct_receive','reconstruct')};full=[];refs=[];pin_sizes=[];proofs=[]
  for i,r in enumerate(rows):
   raw,ns=prof(lambda:full_issue(cap,d,r));times['full_issue'].append(ns);orig,ns=prof(lambda:full_receive(cap,recv,r,raw));times['full_receive'].append(ns);require(orig==raw,'full bytes');pinwire,ns=prof(lambda:pin_table_pack([raw]));times['pin_issue'].append(ns);pin_sizes.append(len(pinwire));
   def pinrecv():
    unpacked=pin_table_unpack(pinwire);return full_receive(cap,recv,r,unpacked[0])
   q,ns=prof(pinrecv);times['pin_receive'].append(ns);require(q==raw,'pin exact proof');ref,ns=prof(lambda:sender.issue(r));times['ref_issue'].append(ns);got,ns=prof(lambda:recv.receive(ref,r));times['ref_receive'].append(ns);require(got.wire()==raw,'reference receiver exact proof');rest,ns=prof(lambda:reconstruct(ref,sender.snapshot,r));times['reconstruct'].append(ns);require(rest==raw,'reference structural exact reconstruction')
   if i in (0,10):_,ns=prof(lambda:actual_direct(cap,body,reg,r,raw));times['direct_receive'].append(ns)
   full.append(raw);refs.append(ref);proofs.append(dict(index=i,kind=r['kind'],factor=r['factor'],label=r['label'],marker_pins=r['pins'],winner=got.result['winner'],status=got.result['status'],full_sha=h(raw),ref_sha=h(ref),full_bytes=len(raw),ref_bytes=len(ref),pin_bytes=len(pinwire)))
  batch,batch_pack=prof(lambda:pin_table_pack(full));unpacked,batch_unpack=prof(lambda:pin_table_unpack(batch));require(unpacked==full,'batch pin exact reconstruction');n=0;r=rows[n];raw=full[n];ref=refs[n];pinwire=pin_table_pack([raw]);heap={}
  functions={'full_issue':lambda:full_issue(cap,d,r),'full_receive':lambda:full_receive(cap,recv,r,raw),'pin_issue':lambda:pin_table_pack([raw]),'pin_receive':lambda:full_receive(cap,recv,r,pin_table_unpack(pinwire)[0]),'ref_issue':lambda:sender.issue(r),'ref_receive':lambda:recv.receive(ref,r),'reconstruct':lambda:reconstruct(ref,sender.snapshot,r),'direct_receive':lambda:actual_direct(cap,body,reg,r,raw)}
  for name,fn in functions.items():tracemalloc.start();f=fn();_,heap[name]=tracemalloc.get_traced_memory();tracemalloc.stop()
  # Record realistic one-query cold overhead, batch amortization and exact wire.
  total_full=sum(map(len,full));total_ref=sum(map(len,refs));phase=dict(size=size,source_state=d.state,roster_pin=d.roster_sha,source_expansion=delta,snapshot_sha=sender.snapshot_sha,snapshot_bytes=len(sender.snapshot),snapshot_issue_ns=snap_ns,snapshot_verify_ns=verify_ns,times=times,heap=heap,proofs=proofs,batch=dict(full_bytes=total_full,pin_single_bytes=sum(pin_sizes),pin_batch_bytes=len(batch),snapshot_plus_refs_bytes=len(sender.snapshot)+total_ref,refs_bytes=total_ref,pin_batch_pack_ns=batch_pack,pin_batch_unpack_ns=batch_unpack),cold_one_query=dict(full=len(full[0]),snapshot_plus_ref=len(sender.snapshot)+len(refs[0])));phases.append(phase);print(seed,size,phase['batch'],{k:round(statistics.median(v)/1e6,3) for k,v in times.items()},flush=True)
 # Follow actual changes with independent cached receiver sessions: full reissue vs bounded delta.
 sender=Sender(d,cap);recv_full=Receiver(body,reg,reg[0],7,('content','content2'),cap,sender.snapshot);recv_delta=Receiver(body,reg,reg[0],7,('content','content2'),cap,sender.snapshot);row=rows[0];changed=[]
 def transition(name,ops):
  nonlocal sender
  base=sender.snapshot;old_query=sender.issue(row);old_state=body._state();operation=d.update(ops);require(d.state[1:]==old_state[1:] and d.state[0]>old_state[0],'expected same M/directory source-only operation');require(stale(lambda:recv_delta.receive(old_query,row)),'stale source ref');sender,new_issue=prof(lambda:Sender(d,cap));dr,delta_issue=prof(lambda:build_delta(base,sender.snapshot));require(apply_delta(base,dr)==sender.snapshot,'delta not exact');_,full_verify=prof(lambda:recv_full.replace(sender.snapshot));_,delta_verify=prof(lambda:recv_delta.delta(dr));require(recv_full.snapshot==recv_delta.snapshot,'receiver snapshot mismatch');ref=sender.issue(row);q1=recv_full.receive(ref,row);q2=recv_delta.receive(ref,row);direct=full_issue(cap,d,row);require(q1.wire()==q2.wire()==direct and reconstruct(ref,sender.snapshot,row)==direct,'delta source proof mismatch');require(stale(lambda:recv_delta.receive(old_query,row)),'old ref accepted');require(stale(lambda:recv_delta.delta(dr)),'reordered delta accepted');changed.append(dict(name=name,operation=operation,full_bytes=len(sender.snapshot),delta_bytes=len(dr),full_issue_ns=new_issue,delta_issue_ns=delta_issue,full_verify_ns=full_verify,delta_verify_ns=delta_verify,query_status=q1.result['status'],winner=q1.result['winner'],proof_sha=h(direct),snapshot_sha=sender.snapshot_sha,delta_sha=h(dr),stale_refused=True,reordered_refused=True));print(seed,name,len(sender.snapshot),len(dr),q1.result['status'],flush=True)
 tag=reg[0];ident=row['key'][5];unrel=tuple(Write(packet(tag+'-unrelated',f'{tag}-unrelated-{g}',ident,'context-input','descriptor-value',EMPTY,row['field'],(tag,'unrelated',0)),None) for g in (0,1));transition('unrelated_graph_only',unrel)
 v=w['banks'][row['factor']][row['label']][0];extra=f'{tag}-input-1100';ops=tuple(Write(packet(tag+'-dup',f'{tag}-dup-{g}',extra,row['factor']+'-descriptor','descriptor-value',EMPTY,v,reg),None) for g in (0,1));transition('hidden_duplicate',ops);require(changed[-1]['winner'] is None,'hidden competitor bypass');pins=tuple(_receipt(p) for p,o in body.owner._active.values() if o.event.endswith('-dup'));require(len(pins)==2,'missing duplicate witnesses');obj=next(decode(raw) for op,raw in reversed(body.owner._journal) if op=='write' and decode(raw)['source']==pins[0][0]);obj['revision']=1;different=random_field(np.random.default_rng(seed+47));obj['after']={LABELS[i]:list(v) for i,l,v in different.rows};obj['after_levels']={LABELS[i]:l for i,l,v in different.rows};transition('descriptor_conflict',(Write(encode(obj),0),));require(changed[-1]['query_status']=='unbounded_descriptor_competitor','conflict accepted');now=tuple(_receipt(body.owner._active[p[0]][0]) for p in pins);transition('duplicate_revoke',tuple(Revoke(p) for p in now))
 result=dict(seed=seed,width=w['width'],phases=phases,transitions=changed);Path(f'world-{seed}.json').write_bytes(encode(result));return result
if __name__=='__main__':
 tr=[create(s,'train') for s in SPLITS['train']];ca=[create(s,'cal') for s in SPLITS['cal']];cap=CompactCapability(tr,ca,lock());out=[run(s,cap) for s in TRIALS];Path('summary.json').write_bytes(encode(out))
