import json,time,tracemalloc,statistics
from pathlib import Path
import numpy as np
from compact import CompactCapability,QueryDirectory,safe_query,deep_size
from safe import verify_policy,EXPECTED_POLICY
from lineage import Capability,query
from history import exact_sticky
from panel import create,SPLITS
from world import packet,EMPTY,random_field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt
from factor import sha
TRIALS=(68101,68103,68109)

def lock():
 x=json.loads((Path(__file__).parent.parent/'purple-hkb-expert-bank-jan01/locked.json').read_bytes());require(sha(x['locked'])==x['sha256']==EXPECTED_POLICY,'untrusted policy');return x

def cold(train,cal,x):
 policy=verify_policy(train,cal,x);items=tuple((f'{split}-{w["seed"]}',w['interface'],w['registry']) for split,ws in [('train',train),('cal',cal)] for w in ws);return Capability(items,policy,x['sha256'])

def profile(fn):
 t=time.perf_counter_ns();a=fn();ns=time.perf_counter_ns()-t;return a,ns

def expand(w,directory,from_n,to_n):
 rng=np.random.default_rng(w['seed']+to_n);tag=w['registry'][0];ops=[]
 for fi,f in enumerate(('context','role')):
  for i in range(from_n,to_n):
   ident=f'{tag}-input-{220+fi*30+i}';v=random_field(rng);ops.extend(Write(packet(f'{tag}-extra-{f}-{i}',f'{tag}-extra-{f}-{i}-{g}',ident,f+'-descriptor','descriptor-value',EMPTY,v,w['registry']),None) for g in (0,1))
 return directory.update(tuple(ops))

def run(seed):
 tr=[create(s,'train') for s in SPLITS['train']];ca=[create(s,'cal') for s in SPLITS['cal']];x=lock();old,old_ns=profile(lambda:cold(tr,ca,x));new,new_ns=profile(lambda:CompactCapability(tr,ca,x));base={n:dict(v) for n,v in old.refs.items()};starts={n:len(body.owner._journal) for n,body,reg in old.items};require(old.validity()==new.validity(),'initial capability mismatch');require(all({__import__('hashlib').sha256(encode(p)).digest():bytes.fromhex(v) for p,v in old.refs[n].items()}==dict(new.index[n]) for n in old.refs),'compact exact dependency digest mismatch');w=create(seed,'held');body=w['interface'];reg=w['registry'];directory,dir_ns=profile(lambda:QueryDirectory(body,reg,reg[0],7,('content','content2')));rows=[]
 for f in ('context','role'):
  for kind in ('clean','noisy','partial','mixed','unknown'):
   rows.extend([r for r in w['rows'] if r['factor']==f and r['domain']=='old' and r['kind']==kind][:2])
 # 20 mixed query probes/scale, no policy tuning. No-cache full support history
 # evaluated one context and one role query per scale; per-query candidate proof exact.
 phases=[];previous=4
 for size in (4,8,16):
  delta=None;update_ns=None
  if size!=previous:delta,update_ns=profile(lambda:expand(w,directory,previous,size));previous=size
  require(all(len(directory.rows[f])==size for f in ('context','role')),'unexpected actual roster size');proofs=[];times={'old':[],'compact':[],'history':[]};heap={}
  for i,r in enumerate(rows):
   a,ns=profile(lambda:query(body,reg,reg[0],7,('content','content2'),r,old.policy,old.validity()));times['old'].append(ns)
   z,ns=profile(lambda:safe_query(new,directory,r));times['compact'].append(ns);require(sha(a)==sha(z),'compact proof mismatch')
   h=None
   if i in (0,10):h,ns=profile(lambda:query(body,reg,reg[0],7,('content','content2'),r,old.policy,exact_sticky(old.items,base,starts)));times['history'].append(ns);require(sha(h)==sha(z),'full history proof mismatch')
   proofs.append(dict(index=i,factor=r['factor'],kind=r['kind'],marker_pins=r['pins'],winner=z['winner'],status=z['status'],proof_sha=sha(z),old_proof_sha=sha(a),history_proof_sha=None if h is None else sha(h)))
  r=rows[0];functions={'old':lambda:query(body,reg,reg[0],7,('content','content2'),r,old.policy,old.validity()),'compact':lambda:safe_query(new,directory,r),'history':lambda:query(body,reg,reg[0],7,('content','content2'),r,old.policy,exact_sticky(old.items,base,starts))}
  for n,fn in functions.items():
   tracemalloc.start();q=fn();_,heap[n]=tracemalloc.get_traced_memory();tracemalloc.stop();require(sha(q)==proofs[0]['proof_sha'],'traced proof mismatch')
  phases.append(dict(size=size,delta=delta,update_ns=update_ns,roster_pin=directory.roster_sha,roster_reads=directory.reads,roster_memory=directory.footprint(),times=times,heap=heap,proofs=proofs));print(seed,size,{n:round(statistics.median(v)/1e6,3) for n,v in times.items()},heap,flush=True)
 # Actual extra competitor duplicate and revoke, directory refresh local proof.
 r=rows[0];v=w['banks'][r['factor']][r['label']][0];ident=f'{reg[0]}-input-298';ops=tuple(Write(packet(f'{reg[0]}-hidden-dup',f'{reg[0]}-hidden-dup-{g}',ident,r['factor']+'-descriptor','descriptor-value',EMPTY,v,reg),None) for g in (0,1));before=directory.reads;d=directory.update(ops);a=query(body,reg,reg[0],7,('content','content2'),r,old.policy,old.validity());z=safe_query(new,directory,r);require(sha(a)==sha(z) and z['winner'] is None,'hidden competitor bypass');pins=tuple(_receipt(p) for p,o in body.owner._active.values() if o.event.endswith('hidden-dup'));require(len(pins)==2,'missing hidden receipts');d2=directory.update(tuple(Revoke(p) for p in pins));a2=query(body,reg,reg[0],7,('content','content2'),r,old.policy,old.validity());z2=safe_query(new,directory,r);require(sha(a2)==sha(z2),'query roster removal mismatch');hidden=dict(insert=d,remove=d2,reads=directory.reads-before,insert_sha=sha(z),remove_sha=sha(z2),insert_status=z['status'],remove_status=z2['status']);
 # Training unrelated graph-only and actual support revoke through compact adapter.
 tw=tr[TRIALS.index(seed)];n=f'train-{tw["seed"]}';rr=next(r for r in tw['rows'] if r['label'] is not None and r['factor']=='context');st=tw['interface']._state();tag=tw['registry'][0];unrel=tuple(Write(packet(f'{tag}-compact-unrelated',f'{tag}-compact-unrelated-{g}',rr['key'][5],'context-input','descriptor-value',EMPTY,rr['field'],(tag,'unrelated',0)),None) for g in (0,1));du,uns=profile(lambda:new.update(n,unrel));require(du['valid']=={'context':True,'role':True} and st[1:]==tw['interface']._state()[1:],'unrelated invalidation');p=rr['supervision_pins'][0];dr,rns=profile(lambda:new.update(n,(Revoke(p),)));require(dr['valid']=={'context':False,'role':True} and new.validity()==exact_sticky(new.items,base,starts),'compact source retirement mismatch');training=dict(unrelated=du,unrelated_ns=uns,revoke=dr,revoke_ns=rns,after=new.footprint())
 data=dict(seed=seed,width=w['width'],policy=x['sha256'],old_bootstrap_ns=old_ns,compact_bootstrap_ns=new_ns,query_directory_bootstrap_ns=dir_ns,old_index_python_bytes=deep_size(old.refs),old_serialized_bytes=old.footprint(),compact_index=new.footprint(),phases=phases,hidden=hidden,training=training);Path(f'world-{seed}.json').write_bytes(encode(data));return data
if __name__=='__main__':Path('summary.json').write_bytes(encode([run(seed) for seed in TRIALS]))
