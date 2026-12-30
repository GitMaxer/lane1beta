#!/usr/bin/env python3
import argparse,base64,gzip,json,hashlib,math
from pathlib import Path
import numpy as np

def audit(raw,source):
 r=json.loads(raw);v=json.loads(source);h=lambda b:hashlib.sha256(b).hexdigest();assert r['v29_raw_sha']==h(source);groups={}
 for x in v['source_records']:groups.setdefault(str(x['seed']),[]).append(x)
 count=0;decisions=0;maxnorm=0;maxangle=0
 for seed,x in r['cohorts'].items():
  rows=groups[seed];train=[k for k,z in enumerate(rows)if z['key'].startswith('train-')];held=[k for k in range(len(rows))if k not in train];refs=sorted({z['ref']for z in rows});assert len(train)==8 and len(held)==24
  for mode,receipts in x['receipt'].items():
   q=[];y=[]
   for z,s in zip(rows,receipts):
    a=np.frombuffer(base64.b64decode(z['input']['b64']),dtype='<f4').astype(np.float64);b=base64.b64decode(s['q_b64']);t=np.frombuffer(b,dtype='<f4').astype(np.float64);assert h(b)==s['q_sha']and s['key']==z['key'];ratio=np.linalg.norm(t)/np.linalg.norm(a);ang=math.acos(float(np.clip((a/np.linalg.norm(a))@(t/np.linalg.norm(t)),-1,1)));count+=1
    if mode=='raw':assert s['q_sha']==z['input']['sha256']
    else:assert abs(ratio-1)<2e-6 and abs(ang-.35)<2e-6;maxnorm=max(maxnorm,abs(ratio-1));maxangle=max(maxangle,abs(ang-.35))
    q.append(t/np.linalg.norm(t))
   c={ref:np.mean([q[j]for j in train if rows[j]['ref']==ref],axis=0)for ref in refs};c={ref:a/np.linalg.norm(a)for ref,a in c.items()};m=x['metrics'][mode]
   for i,z in zip(held,m['rows']):
    assert rows[i]['key']==z['key'];target=(rows[i]['ref'],rows[i]['role']);p=[float(q[i]@q[j])for j in train if (rows[j]['ref'],rows[j]['role'])==target];n=[float(q[i]@q[j])for j in train if (rows[j]['ref'],rows[j]['role'])!=target];assert len(p)==1 and len(n)==7;im=float(q[i]@c[target[0]])-max(float(q[i]@t)for ref,t in c.items()if ref!=target[0]);assert abs(p[0]-max(n)-z['role_key_margin'])<1e-12 and abs(im-z['identity_centroid_margin'])<1e-12;decisions+=1
   assert m['role_key_positive']==sum(z['role_key_margin']>1e-10 for z in m['rows'])and m['identity_centroid_positive']==sum(z['identity_centroid_margin']>1e-10 for z in m['rows'])
 return dict(audit='PASS',raw_sha=h(raw),detached_q_records=count,held_decisions=decisions,max_norm_error=maxnorm,max_angle_error=maxangle,release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('source',type=Path);a=p.parse_args();print(json.dumps(audit(gzip.decompress(a.raw.read_bytes()),gzip.decompress(a.source.read_bytes())),sort_keys=True,indent=2))
