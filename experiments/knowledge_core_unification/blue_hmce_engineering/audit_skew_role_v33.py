#!/usr/bin/env python3
import argparse,base64,gzip,json,hashlib,math
from pathlib import Path
import numpy as np

def audit(raw,source):
 h=lambda b:hashlib.sha256(b).hexdigest();r=json.loads(raw);v=json.loads(source);assert r['v29_raw_sha']==h(source);ops={}
 for mode,z in r['operator_payloads'].items():
  b=base64.b64decode(z['bytes_b64']);assert h(b)==z['sha256']and z['shape']==[64,64];j=np.frombuffer(b,dtype='<f8').reshape(64,64);assert np.max(np.abs(j+j.T))<1e-10 and np.max(np.abs(j.T@j-np.eye(64)))<1e-10 and np.max(np.abs(j@j+np.eye(64)))<1e-10;ops[mode]=j
 groups={};count=0;decisions=0;norm=0;angle=0
 for x in v['source_records']:groups.setdefault(str(x['seed']),[]).append(x)
 for seed,data in r['cohorts'].items():
  rows=groups[seed];train=[k for k,z in enumerate(rows)if z['key'].startswith('train-')];held=[k for k in range(len(rows))if k not in train];refs=sorted({z['ref']for z in rows});assert len(train)==8 and len(held)==24
  for mode,x in data.items():
   q=[]
   for z,s in zip(rows,x['receipts']):
    a=np.frombuffer(base64.b64decode(z['input']['b64']),dtype='<f4').astype(np.float64);b=base64.b64decode(s['q_b64']);t=np.frombuffer(b,dtype='<f4').astype(np.float64);assert h(b)==s['q_sha']and s['key']==z['key'];ratio=np.linalg.norm(t)/np.linalg.norm(a);ang=math.acos(float(np.clip((a/np.linalg.norm(a))@(t/np.linalg.norm(t)),-1,1)));count+=1
    if mode=='raw':assert s['q_sha']==z['input']['sha256']
    else:assert abs(ratio-1)<2e-6 and abs(ang-.35)<2e-6;norm=max(norm,abs(ratio-1));angle=max(angle,abs(ang-.35))
    q.append(t/np.linalg.norm(t))
   c={ref:np.mean([q[j]for j in train if rows[j]['ref']==ref],axis=0)for ref in refs};c={ref:a/np.linalg.norm(a)for ref,a in c.items()}
   for i,z in zip(held,x['rows']):
    t=(rows[i]['ref'],rows[i]['role']);p=[float(q[i]@q[j])for j in train if (rows[j]['ref'],rows[j]['role'])==t];n=[float(q[i]@q[j])for j in train if (rows[j]['ref'],rows[j]['role'])!=t];m=float(q[i]@c[t[0]])-max(float(q[i]@s)for ref,s in c.items()if ref!=t[0]);assert z['key']==rows[i]['key']and abs(z['role_key_margin']-p[0]+max(n))<1e-12 and abs(z['identity_centroid_margin']-m)<1e-12;decisions+=1
   assert x['role_key_positive']==sum(z['role_key_margin']>1e-10 for z in x['rows'])and x['identity_centroid_positive']==sum(z['identity_centroid_margin']>1e-10 for z in x['rows'])
 cal=r['fit_cal']['cal_alignment'];held=r['held']['alignment'];gate=lambda x:all(a>=b+.01 and a>=c+.01 for a,b,c in zip(x['adaptive'],x['fixed'],x['deranged']));assert r['fit_cal']['qualified']==gate(cal)and r['held']['held_gate']==gate(held)and r['held']['qualified']==(gate(cal)and gate(held));assert not r['release_permitted']
 return dict(audit='PASS',raw_sha=h(raw),operator_payloads=3,detached_q_records=count,held_decisions=decisions,max_norm_error=norm,max_angle_error=angle,cal_gate=gate(cal),held_gate=gate(held),scope='detached source-only geometry, internal role rotation only')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('source',type=Path);a=p.parse_args();print(json.dumps(audit(gzip.decompress(a.raw.read_bytes()),gzip.decompress(a.source.read_bytes())),sort_keys=True,indent=2))
