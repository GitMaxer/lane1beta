#!/usr/bin/env python3
"""Detached immutable exposed4057 actual raw q replay. Does not run organism or fit held.
Train observations use only first actual source_transport within each training prepare.
"""
from __future__ import annotations
import argparse,base64,gzip,hashlib,io,json,sys
from pathlib import Path
import numpy as np,torch
from source_chart_v20 import Chart,MODES,source_chart_keys,require
from run_source_chart_v20 import imports
RAW='c1008f8788cd5ccac2d89f729309329dd374412837cbb1e5e31eb1f9fd4af89b'
PARTS={'raw-4057.jsonl.gz.part-00':'0a07abe8937c4902fc0c01eaafae790f18b8e48f9403d0fbdf3559c51777c3c1','raw-4057.jsonl.gz.part-01':'951ab9c433757b351ff42aae15d0762d353d1764ee3a71aca92d9ef3f30d123e','raw-4057.jsonl.gz.part-02':'f9cbb2e9f3f67fa701dae84213dd148a7f59af5f3ecca51f769abb93f2b948d9'}
class Parts(io.RawIOBase):
 def __init__(self,dir):
  self.paths=iter([dir/n for n in PARTS]);self.f=None
 def readable(self):return True
 def readinto(self,b):
  while True:
   if self.f is None:
    p=next(self.paths,None)
    if p is None:return 0
    self.f=p.open('rb')
   n=self.f.readinto(b)
   if n:return n
   self.f.close();self.f=None
 def close(self):
  if self.f is not None:self.f.close()
  super().close()
def sha_file(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def tensor(x):
 b=base64.b64decode(x['b64'],validate=True);require(x['dtype']=='float32'and x['shape']==[64] and len(b)==256 and hashlib.sha256(b).hexdigest()==x['sha256'],'exact archived typed q bytes');return torch.from_numpy(np.frombuffer(b,dtype='<f4').copy())
def metrics(panel,S,keys):
 def u(t):a=t.numpy().astype(np.float64);return a/np.linalg.norm(a)
 stats={k:[]for k in ('same_ref_opposite_role','same_ref_same_role','other_ref_same_role','other_ref_opposite_role')}
 for i,a in enumerate(S):
  for b in S[:i]:
   ka,kb=keys[a],keys[b];same_ref=ka[2]==kb[2];same_role=ka[1]==kb[1]
   k=('same_ref' if same_ref else 'other_ref')+'_'+('same_role'if same_role else 'opposite_role');stats[k].append(float(u(panel[a])@u(panel[b])))
 return {k:dict(n=len(v),median=float(np.median(v)),min=min(v),max=max(v))for k,v in stats.items()}
def main():
 p=argparse.ArgumentParser();p.add_argument('--donor',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=a.donor.resolve();rh,sh,ph=imports(d);S,_,_=ph.inventory();keys={s.source_id:sh.source_key(s)for s in S};known=source_chart_keys(S,sh.source_key);charts={m:Chart(known,m)for m in MODES}
 require(all(sha_file(d/n)==v for n,v in PARTS.items()),'immutable actual compressed bytes');h=hashlib.sha256();active=None;seen=False;cnt=0;post={};observations=[]
 with gzip.GzipFile(fileobj=io.BufferedReader(Parts(d)))as f:
  for l in f:
   h.update(l);r=json.loads(l)
   if r.get('arm')!='source_cue':continue
   if r['stage']=='hmce_begin':require(r['train']is True and r['split']=='train','actual teacher source witness');active=r['source'];seen=False
   elif r['stage']=='source_transport':
    require(r['source']==active and active.startswith('train-'),'actual current source training q')
    if not seen:
     q=tensor(r['input']);before={m:c.digest()for m,c in charts.items()};obs={m:c.observe(q,keys[active],training=True)for m,c in charts.items()};cnt+=1;seen=True;observations.append(dict(current=active,input=r['input'],before=before,after={m:x['state']['state_sha']for m,x in obs.items()}))
   elif r['stage']=='panel' and r['tag']=='post':
    found=[e for e in r['geometry'] if e['stage']=='source_transport'];require(found,'actual archived post native source transport');post[r['key']]=tensor(found[0]['input'])
 require(h.hexdigest()==RAW and cnt==72 and len(post)==32,'exact historical full raw and balanced actual training observations/post source checks')
 require(all(c.summary()['observed']==72 and all(n==9 for pair in c.summary()['counts']for n in pair)for c in charts.values()),'actual exact chart balanced counts')
 source_ids=sorted(post);panels={'actual_q':post};
 for m,c in charts.items():
  before=c.digest();panels[m]={k:c.transport(q,keys[k],training=False)[0]for k,q in post.items()};require(c.digest()==before,'held/read chart frozen')
 # Existing exposed chart transport control with EXACT same archived q, not a new native rollout.
 for m in ('source_cue','common_cue_sham'):panels[m]={k:rh.g11.transport(q,keys[k],m)[0]for k,q in post.items()}
 result=dict(raw_verified=h.hexdigest(),actual_historical_train_observations=cnt,actual_historical_post_q=len(post),charts={m:c.summary()for m,c in charts.items()},observations=observations,
             geometry={m:metrics(panel,source_ids,keys)for m,panel in panels.items()},held_geometry={m:metrics(panel,[k for k in source_ids if not k.startswith('train-')],keys)for m,panel in panels.items()},native_owner_allocated=False,trained_native_gain=False,exposed_causal_localization_only=True)
 with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
 print(json.dumps({k:result[k]for k in ('actual_historical_train_observations','actual_historical_post_q','held_geometry','charts')},sort_keys=True))
if __name__=='__main__':main()
