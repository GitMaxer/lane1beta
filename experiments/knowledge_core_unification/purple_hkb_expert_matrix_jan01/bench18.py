import json,time,tracemalloc,statistics
from pathlib import Path
from hashlib import sha256
import numpy as np
from compact import CompactCapability,QueryDirectory,safe_query
from matrix import MatrixDirectory,safe_matrix,scalar_rank,vector_rank,decision,ERR
from bench17 import lock
from panel import create,SPLITS
from scaled_world import create as held_create
from world import packet,EMPTY,random_field
from factor import sha,vector,Policy
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt
from history import exact_sticky
TRIALS=(69101,69103,69109)

def expand(w,directory,from_n,to_n):
 rng=np.random.default_rng(w['seed']+to_n);tag=w['registry'][0];ops=[]
 for fi,f in enumerate(('context','role')):
  for i in range(from_n,to_n):
   ident=f'{tag}-input-{300+fi*300+i}';v=random_field(rng);ops.extend(Write(packet(f'{tag}-matrix-{f}-{i}',f'{tag}-matrix-{f}-{i}-{g}',ident,f+'-descriptor','descriptor-value',EMPTY,v,w['registry']),None) for g in (0,1))
 out=[];t=time.perf_counter_ns()
 for i in range(0,len(ops),64):out.append(directory.update(tuple(ops[i:i+64])))
 return dict(transactions=out,ns=time.perf_counter_ns()-t)

def timed(fn):
 t=time.perf_counter_ns();a,d=fn();q=encode(a);pin=sha256(q).hexdigest();return a,d,pin,len(q),time.perf_counter_ns()-t

def diagnostics(dir,row,policy,ds):
 b=dir.blocks[row['factor']];x,ks=b.arrays();mx,mk=vector(row['field']);spec=policy['modes']['dual'][row['factor']];p=Policy(**spec['policy']);maxerr=0.;rank_count=0
 for weights,z in zip(spec['weights'],ds):
  rank=scalar_rank(mx,mk,x,ks,b.ids,np.asarray(weights),p);require(z['winner']==decision(rank,p),'scalar/vector decision mismatch');require([i[0] for i in z['top2']]==[i[0] for i in rank[:2]],'scalar/vector top-two ordering mismatch')
  for a,c in zip(rank[:2],z['top2']):maxerr=max(maxerr,abs(a[1]-c[1]));rank_count+=1
 return maxerr,rank_count

def edge_diagnostics(dir,row,policy):
 b=dir.blocks[row['factor']];x,ks=b.arrays();mx,mk=vector(row['field']);spec=policy['modes']['dual'][row['factor']];base=Policy(**spec['policy']);out=[]
 for weights in spec['weights']:
  w=np.asarray(weights);rank=scalar_rank(mx,mk,x,ks,b.ids,w,base)
  if len(rank)<2:continue
  score=rank[0][1];gap=rank[1][1]-score
  # Artificial thresholds exactly on source score/margin and adjacent floats.
  # Diagnostic only, never actual licensed policy or candidate admission.
  if gap>1e-7:
   for distance in (np.nextafter(score,-np.inf),score,np.nextafter(score,np.inf)):
    for margin in (np.nextafter(gap,-np.inf),gap,np.nextafter(gap,np.inf)):
     p=Policy(float(distance),float(margin),base.min_coverage);a=decision(rank,p);z,r,reason=vector_rank(mx,mk,x,ks,b.ids,w,p,'partition');require(a==z and reason!='certified_vector','threshold-edge guard failure');out.append(dict(distance=float(distance),margin=float(margin),winner=z,reason=reason))
 return out

def run(seed,cap):
 w=held_create(seed,'held');body=w['interface'];reg=w['registry'];t=time.perf_counter_ns();directory=MatrixDirectory(body,reg,reg[0],7,('content','content2'));boot=time.perf_counter_ns()-t;previous=4;rows=[]
 for f in ('context','role'):
  for kind in ('clean','noisy','partial','mixed','unknown'):
   rows.extend([r for r in w['rows'] if r['factor']==f and r['domain']=='old' and r['kind']==kind][:2])
 # Include actual conflict splice cue as held ambiguity control, 22 queries/scale.
 rows.extend([r for r in w['rows'] if r['kind']=='cross_expert_splice' and r['domain']=='old'][:2]);phases=[]
 for size in (32,64,128):
  delta=expand(w,directory,previous,size);previous=size;require(all(len(b.ids)==size for b in directory.blocks.values()),'actual roster count');t=time.perf_counter_ns();old=QueryDirectory(body,reg,reg[0],7,('content','content2'));old_boot=time.perf_counter_ns()-t;require(all(tuple(old.rows[f])==directory.blocks[f].ids for f in ('context','role')),'roster identity mismatch');times={n:[] for n in ('compact','sort','partition')};heaps={};proofs=[];maxerr=0.;rankcount=0;fallbacks={};wire=[]
  for i,r in enumerate(rows):
   a,d,h,n,ns=timed(lambda:(safe_query(cap,old,r),[]));times['compact'].append(ns);wire.append(n);z={}
   for mode in ('sort','partition'):
    q,diag,pin,nn,ms=timed(lambda:safe_matrix(cap,directory,r,mode));times[mode].append(ms);require(h==pin and nn==n,'complete proof wire mismatch');err,c=diagnostics(directory,r,cap.policy,diag);maxerr=max(maxerr,err);rankcount+=c
    for one in diag:fallbacks[one['reason']]=fallbacks.get(one['reason'],0)+1
    z[mode]=dict(proof_sha=pin,diagnostics=diag)
   proofs.append(dict(index=i,factor=r['factor'],kind=r['kind'],label=r['label'],winner=a['winner'],status=a['status'],proof_sha=h,wire_bytes=n,methods=z))
  row=rows[0];functions={'compact':lambda:(safe_query(cap,old,row),[]),'sort':lambda:safe_matrix(cap,directory,row,'sort'),'partition':lambda:safe_matrix(cap,directory,row,'partition')}
  for mode,fn in functions.items():
   tracemalloc.start();a,d,h,n,ns=timed(fn);_,heaps[mode]=tracemalloc.get_traced_memory();tracemalloc.stop();require(h==proofs[0]['proof_sha'],'traced proof mismatch')
  # Strong score-only exact vector full scan vs partition, same already-qualified
  # source roster; no proof serialization or repeated marker-source read here.
  b=directory.blocks['context'];x,ks=b.arrays();mx,mk=vector(row['field']);spec=cap.policy['modes']['dual']['context'];p=Policy(**spec['policy']);weights=[np.asarray(z) for z in spec['weights']];iters=128;kernel={}
  for mode in ('scalar','sort','partition'):
   t=time.perf_counter_ns()
   for _ in range(iters):
    if mode=='scalar':rr=[decision(scalar_rank(mx,mk,x,ks,b.ids,wgt,p),p) for wgt in weights]
    else:
     shared=np.sum((mx[None,:,:]-x)**2,axis=2);rr=[vector_rank(mx,mk,x,ks,b.ids,wgt,p,mode,shared)[0] for wgt in weights]
   kernel[mode]=dict(ns=(time.perf_counter_ns()-t)/iters,iterations=iters,winners=rr)
  require(kernel['scalar']['winners']==kernel['sort']['winners']==kernel['partition']['winners'],'kernel parity')
  edge=edge_diagnostics(directory,row,cap.policy)
  phases.append(dict(size=size,delta=delta,old_bootstrap_ns=old_boot,old_roster=old.footprint(),matrix_roster=directory.footprint(),source_reads=directory.reads,times=times,heap=heaps,kernel=kernel,proofs=proofs,wire_median=statistics.median(wire),max_score_error=maxerr,top2_items=rankcount,fallbacks=fallbacks,artificial_boundary=edge));print(seed,size,{n:round(statistics.median(v)/1e6,3) for n,v in times.items()},kernel,heaps,flush=True)
 # Actual exact duplicate and near duplicate field, source revision/conflict and revoke.
 r=rows[0];v=w['banks'][r['factor']][r['label']][0];ident=f'{reg[0]}-input-1100';ops=tuple(Write(packet(f'{reg[0]}-dup-matrix',f'{reg[0]}-dup-matrix-{g}',ident,r['factor']+'-descriptor','descriptor-value',EMPTY,v,reg),None) for g in (0,1));before=directory.reads;d=directory.update(ops);old=QueryDirectory(body,reg,reg[0],7,('content','content2'));a=safe_query(cap,old,r);z,diag=safe_matrix(cap,directory,r,'partition');require(sha(a)==sha(z) and z['winner'] is None,'duplicate source competitor hidden');require(any(q['reason']=='rank_boundary' for q in diag),'expected exact tie fallback');pins=tuple(_receipt(p) for p,o in body.owner._active.values() if o.event.endswith('dup-matrix'));require(len(pins)==2,'missing actual dup receipts')
 # Source conflict (one witness changes descriptor), then complete revoke using current pins.
 from experiments.knowledge_core_unification.hkb.contract import decode,LABELS
 obj=next(decode(raw) for op,raw in reversed(body.owner._journal) if op=='write' and decode(raw)['source']==pins[0][0]);obj['revision']=1;different=random_field(np.random.default_rng(seed+47));obj['after']={LABELS[i]:list(v) for i,l,v in different.rows};obj['after_levels']={LABELS[i]:l for i,l,v in different.rows};d2=directory.update((Write(encode(obj),0),));old=QueryDirectory(body,reg,reg[0],7,('content','content2'));a2=safe_query(cap,old,r);z2,dg=safe_matrix(cap,directory,r,'partition');require(sha(a2)==sha(z2) and z2['status']=='unbounded_descriptor_competitor','unqualified competitor bypass');now=tuple(_receipt(body.owner._active[p[0]][0]) for p in pins);d3=directory.update(tuple(Revoke(p) for p in now));old=QueryDirectory(body,reg,reg[0],7,('content','content2'));a3=safe_query(cap,old,r);z3,dg=safe_matrix(cap,directory,r,'partition');require(sha(a3)==sha(z3),'post revoke proof mismatch');hidden=dict(insert=d,conflict=d2,remove=d3,insert_status=z['status'],insert_diag=diag,conflict_status=z2['status'],remove_status=z3['status'],proofs=[sha(z),sha(z2),sha(z3)],local_reads=directory.reads-before)
 data=dict(seed=seed,width=w['width'],policy=cap.pin,matrix_initial_bootstrap_ns=boot,phases=phases,hidden=hidden);Path(f'world-{seed}.json').write_bytes(encode(data));return data
if __name__=='__main__':
 tr=[create(s,'train') for s in SPLITS['train']];ca=[create(s,'cal') for s in SPLITS['cal']];cap=CompactCapability(tr,ca,lock());out=[run(s,cap) for s in TRIALS];Path('summary.json').write_bytes(encode(out))
