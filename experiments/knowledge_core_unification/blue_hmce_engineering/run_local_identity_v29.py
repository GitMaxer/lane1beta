#!/usr/bin/env python3
"""Frozen cross-seed actual pristine source input role axis (detached) and sparse stress."""
import argparse,base64,gzip,json,hashlib
from collections import Counter
from pathlib import Path
from itertools import combinations
import numpy as np
from local_identity_geometry_v29 import Axis,Registry,Observation,ROLES,anchor,unit
from typed_geometry import require,sha,canon

SEEDS=(4051,4057,4073);SPLITS=('fit','cal','heldout')
def tensor(t):
 b=base64.b64decode(t['b64'],validate=True);require(t['shape']==[64]and t['dtype']=='float32'and len(b)==256 and sha(b)==t['sha256'],'exact observed raw native64 bytes');return b

def load(p,seed,split):
 out=[];records=[];prefix=hashlib.sha256();nbytes=0;arm='M0-source_cue'if seed==4073 else 'source_cue'
 with p.open('rb')as f:
  line=f.readline();prefix.update(line);nbytes+=len(line);start=json.loads(line);require(start['stage']=='start'and start['seed']==seed,'exact fixed seed raw source')
  src={x['source']:x for x in start['source_witnesses']};cases=start['cases_by_mapping']['M0']if seed==4073 else start['cases'];prompts={x['key']:x['prompt']for x in cases}
  for line in f:
   require(line.endswith(b'\n'),'complete raw source prefix');prefix.update(line);nbytes+=len(line);x=json.loads(line)
   if x.get('arm')!=arm or x.get('stage')!='panel' or x.get('tag')!='pre':continue
   if x['split']=='negative':continue
   key=x['key'];require(key in prompts and key in src and x['owner_after']==start['owner']and x['W_after']==start['W'],'strict pristine native owner/W and source join');geo=x['geometry'];a=[z for z in geo if z['stage']=='hmce_begin'];t=[z for z in geo if z['stage']=='source_transport'];require(len(a)==1 and len(t)==2 and a[0]['source']==key and a[0]['train'] is False,'actual read-only source occurrence');a=a[0];w=a['source_witness'];raw=prompts[key].encode();require(w==src[key]['source_witness']and a['prompt_ids']==src[key]['prompt_ids']and sha(raw)==w['raw_sha']==a['raw_sha']and w['authority']=='literal_supplied_grammar_only_no_teacher','literal source witness raw/BPE exact');_,role,ref=w['key'];require(raw[w['span'][0]:w['span'][1]].decode()==ref and w['role']==role and raw[w['query']['span'][0]:w['query']['span'][1]].decode()==role,'exact measured role/ref text spans');b=tensor(t[0]['input']);require(all(z['source']==key for z in t),'same actual source occurrence');cleanup=[z for z in x['events']if z['stage']=='ca3_cleanup'];require(len(cleanup)>=2 and [tensor(z['q'])for z in cleanup[:2]]==[tensor(z['input'])for z in t],'actual ordered cleanup input join');o=Observation(ref,role,w['raw_sha'],f'{seed}:{key}',split,0,b);out.append(o);records.append(dict(seed=seed,split=split,key=key,ref=ref,role=role,source_raw_b64=base64.b64encode(raw).decode(),raw_sha=w['raw_sha'],source_witness=w,prompt_ids=a['prompt_ids'],input=t[0]['input'],cleanup_q=cleanup[0]['q'],second_input=t[1]['input'],second_cleanup_q=cleanup[1]['q'],owner_after=x['owner_after'],W_after=x['W_after'],occurrence=o.occurrence,obs_sha=o.digest))
   if len(out)==32:break
 require(len(out)==32 and len({o.source_sha for o in out})==32 and len({o.ref for o in out})==4 and set(Counter((o.ref,o.role)for o in out).values())=={4},'exact 32 unique pristine actual source occurrences/4x2 balanced pairs');return out,records,dict(seed=seed,prefix_sha=prefix.hexdigest(),prefix_bytes=nbytes,owner=start['owner'],W=start['W'])

def geometry(axis,rows):
 res={};ys={};labels=[]
 for mode in ('raw','active','fixed','adaptive_hypothesis','deranged','dense'):
  q=[];receipts=[]
  for o in rows:
   raw=np.frombuffer(o.q,dtype='<f4');y,meta=(raw,dict(status='stock',angle=0))if mode=='raw'else axis.transport(raw,o.ref,o.role,mode);q.append(unit(y));receipts.append(dict(occurrence=o.occurrence,q_sha=sha(y.tobytes()),q_b64=base64.b64encode(y.tobytes()).decode(),meta=meta))
  d={}
  for i,j in combinations(range(len(rows)),2):
   a,b=rows[i],rows[j];k=('same'if a.ref==b.ref else 'other')+'_ref_'+('same'if a.role==b.role else 'other')+'_role';d.setdefault(k,[]).append(float(q[i]@q[j]))
  res[mode]=dict(pair_median={k:float(np.median(v))for k,v in d.items()},counts={k:len(v)for k,v in d.items()},receipts=receipts)
 return res

def stress():
 reg=Registry(tuple('R%04d'%i for i in range(4)),512);a=Axis(reg);old=[(reg.slot(r),a.direction(r,'sender','fixed').tobytes())for r in reg._ids];events=[]
 for w in range(2):
  obs=[]
  for i in range(4,512):
   r='R%04d'%i
   for role in ROLES:
    raw=f'synthetic observed {r} {role} window {w}'.encode();q=anchor(('stress',r,role,w)).astype('<f4');obs.append(Observation(r,role,sha(raw),sha(raw),'observe',w,q.tobytes()))
  added=reg.admit(obs,w);events.append(dict(window=w,source_count=len(obs),added=list(added)))
 require(len(reg._ids)==512 and old==[(reg.slot(r),a.direction(r,'sender','fixed').tobytes())for r in reg._ids[:4]],'stable old slot and native direction despite identity expansion');h=np.stack([a.direction(r,role,'fixed')for r in reg._ids for role in ROLES]);same=np.sum(h[::2]*h[1::2],axis=1);require(np.max(np.abs(same-.5))<1e-10,'role pair angle invariant across full roster');m=h@h.T;idx=np.triu_indices(len(h),1);diff=(idx[0]//2 != idx[1]//2);z=m[idx][diff];base=np.stack([reg.identity(r)for r in reg._ids]);q=base@base.T;u=q[np.triu_indices(len(base),1)];return dict(active_identity_slots=len(reg._ids),virtual_identity_dimensions=512,native_dimensions=64,old_exact=True,internal_collision_count=0,native_role_pair_cosine=[float(same.min()),float(same.max())],cross_ref_native_cosine=dict(n=len(z),median=float(np.median(z)),p99=float(np.quantile(z,.99)),max=float(z.max()),above_08=int((z>.8).sum())),identity_only_cross_ref_cosine=dict(median=float(np.median(u)),p99=float(np.quantile(u,.99)),max=float(u.max())),events=events,scope='synthetic structural stress, not actual native scaling')

def run(paths):
 allrows=[];rec=[];sources=[]
 for p,seed,split in zip(paths,SEEDS,SPLITS):
  a,b,c=load(p,seed,split);allrows.append(a);rec.extend(b);sources.append(c)
 require(len(set(o.ref for g in allrows for o in g))==12 and len({o.source_sha for g in allrows for o in g})==96,'disjoint seed/ref/source raw FIT/CAL/held');reg=Registry(tuple(sorted(set(o.ref for g in allrows for o in g))),512);a=Axis(reg);r=a.fit(*allrows[:2]);held=a.alignment(allrows[2]);g=geometry(a,allrows[2]);return dict(scope='actual pristine native source q from independent seed and literal refs, detached geometry only; no native owner and no target fields used',source_prefixes=sources,supplied_literal_registry=reg.snapshot(),fit_cal=r,held_alignment=held,held_strict_gain=bool(r['qualified'] and all(z['adaptive_hypothesis']>=z['fixed']+.01 and z['adaptive_hypothesis']>=z['deranged']+.01 for z in held.values())),held_geometry=g,source_records=rec,scale_stress=stress(),native_updates=0,release_permitted=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--inputs',nargs=3,required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--full',required=True,type=Path);a=p.parse_args();d=run(a.inputs);data=canon(d);a.full.write_bytes(gzip.compress(data,compresslevel=9,mtime=0));out={k:v for k,v in d.items()if k not in ('source_records','held_geometry','scale_stress')};out['scale_stress']={k:v for k,v in d['scale_stress'].items()if k!='events'};out['held_geometry']={k:{i:v for i,v in z.items()if i!='receipts'}for k,z in d['held_geometry'].items()};out.update(raw_sha=sha(data),gzip_sha=sha(a.full.read_bytes()));a.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(fit_cal=d['fit_cal'],held=d['held_alignment'],stress=out['scale_stress']),sort_keys=True))
if __name__=='__main__':main()
