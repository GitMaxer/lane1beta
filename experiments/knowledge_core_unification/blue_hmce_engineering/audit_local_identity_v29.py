#!/usr/bin/env python3
"""Independent actual source prefix and detached output geometry audit."""
import argparse,base64,gzip,json,hashlib,math
from pathlib import Path
from itertools import combinations
import numpy as np
from collections import Counter

def sha(x):return hashlib.sha256(x).hexdigest()
def b(t):
 z=base64.b64decode(t['b64'],validate=True);assert len(z)==256 and t['shape']==[64]and t['dtype']=='float32'and sha(z)==t['sha256'];return z

def audit(raw,paths):
 r=json.loads(raw);rec=r['source_records'];by={x['occurrence']:x for x in rec};assert len(by)==96 and len({x['raw_sha']for x in rec})==96 and len({x['ref']for x in rec})==12
 counts=[];equal=0
 for path,meta in zip(paths,r['source_prefixes']):
  seed=meta['seed'];arm='M0-source_cue'if seed==4073 else 'source_cue';p=path.open('rb');h=hashlib.sha256();n=0;join=0
  while n<meta['prefix_bytes']:
   line=p.readline();assert line.endswith(b'\n');n+=len(line);h.update(line);x=json.loads(line)
   if x['stage']=='start':assert x['seed']==seed and x['owner']==meta['owner']and x['W']==meta['W'];continue
   if x.get('stage')!='panel'or x.get('arm')!=arm or x.get('tag')!='pre'or x['split']=='negative':continue
   z=by[f'{seed}:{x["key"]}'];w=z['source_witness'];raws=base64.b64decode(z['source_raw_b64']);assert sha(raws)==z['raw_sha']and w['raw_sha']==z['raw_sha']and raws[w['span'][0]:w['span'][1]].decode()==z['ref']and raws[w['query']['span'][0]:w['query']['span'][1]].decode()==z['role'];assert x['owner_after']==z['owner_after']==meta['owner']and x['W_after']==z['W_after']==meta['W'];t=[y['input']for y in x['geometry']if y['stage']=='source_transport'];c=[y['q']for y in x['events']if y['stage']=='ca3_cleanup'];assert list(map(b,t))==list(map(b,c[:2]))==[b(z['input']),b(z['second_input'])];assert b(z['input'])==b(z['cleanup_q'])and b(z['second_input'])==b(z['second_cleanup_q']);equal+=b(t[0])==b(t[1]);join+=1
  assert n==meta['prefix_bytes']and h.hexdigest()==meta['prefix_sha']and join==32;counts.append(dict(seed=seed,join=join,prefix_sha=h.hexdigest(),prefix_bytes=n))
  p.close()
 held={x['occurrence']:x for x in rec if x['split']=='heldout'};checked=0;maxnorm=0;maxangle=0
 for mode,m in r['held_geometry'].items():
  q=[];l=[]
  for v in m['receipts']:
   z=held[v['occurrence']];x=np.frombuffer(b(z['input']),dtype='<f4').astype(np.float64);yb=base64.b64decode(v['q_b64']);assert sha(yb)==v['q_sha'];y=np.frombuffer(yb,dtype='<f4').astype(np.float64);n=float(np.linalg.norm(y)/np.linalg.norm(x));ang=math.acos(float(np.clip((x/np.linalg.norm(x))@(y/np.linalg.norm(y)),-1,1)));q.append(y/np.linalg.norm(y));l.append(z);checked+=1
   if mode=='raw':assert yb==b(z['input'])
   else:maxnorm=max(maxnorm,abs(n-1));maxangle=max(maxangle,abs(ang-.35));assert abs(n-1)<2e-6 and abs(ang-.35)<2e-6
  d={}
  for i,j in combinations(range(len(l)),2):
   a,b0=l[i],l[j];k=('same'if a['ref']==b0['ref']else 'other')+'_ref_'+('same'if a['role']==b0['role']else 'other')+'_role';d.setdefault(k,[]).append(float(q[i]@q[j]))
  assert all(len(v)==m['counts'][k]and abs(float(np.median(v))-m['pair_median'][k])<1e-12 for k,v in d.items())
 cal=r['fit_cal']['cal_alignment'];helda=r['held_alignment'];assert r['fit_cal']['qualified']==all(z['adaptive']>=z['fixed']+.01 and z['adaptive']>=z['deranged']+.01 for z in cal.values());assert r['held_strict_gain']==(r['fit_cal']['qualified']and all(z['adaptive_hypothesis']>=z['fixed']+.01 and z['adaptive_hypothesis']>=z['deranged']+.01 for z in helda.values()))
 return dict(audit='PASS',raw_sha=sha(raw),native_source_prefixes=counts,actual_pristine_source_occurrences=96,actual_cleanup_joins=192,first_second_input_equal=equal,detached_output_records=checked,max_norm_error=maxnorm,max_angle_error=maxangle,cal_gate=r['fit_cal']['qualified'],held_strict_gain=r['held_strict_gain'],scope='actual source vectors only; no native output/learning intervention')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--inputs',required=True,nargs=3,type=Path);a=p.parse_args();print(json.dumps(audit(gzip.decompress(a.raw.read_bytes()),a.inputs),sort_keys=True,indent=2))
