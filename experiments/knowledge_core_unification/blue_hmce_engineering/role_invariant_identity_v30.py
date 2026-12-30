#!/usr/bin/env python3
"""V30 detached identity retrieval: separate role from identity, no token targets.
Fixed primary rank1, rank2..4 ablations; FIT4051/CAL4057/HELD4073 disjoint.
Local per-seed role subspace uses only 8 literal TRAIN source q, never held.
"""
from __future__ import annotations
import argparse,base64,gzip,json,hashlib
from pathlib import Path
from itertools import product
import numpy as np
from collections import defaultdict

def require(c,m):
 if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def unit(a):
 a=np.asarray(a,dtype=np.float64);n=np.linalg.norm(a);require(np.isfinite(a).all()and n>1e-10,'nondegenerate observed source vector');return a/n

def load(p):
 raw=gzip.decompress(p.read_bytes());r=json.loads(raw);require(len(r['source_records'])==96 and len({z['raw_sha']for z in r['source_records']})==96,'exact independent V29 raw source record count');groups={}
 for z in r['source_records']:
  seed=z['seed'];require(z['ref']==z['source_witness']['key'][2]and z['role']==z['source_witness']['key'][1],'actual literal observed source key');x={}
  for name,k,c in [('raw_first','input','cleanup_q'),('raw_second','second_input','second_cleanup_q')]:
   t=z[k];b=base64.b64decode(t['b64'],validate=True);require(sha(b)==t['sha256']==z[c]['sha256']and len(b)==256,'actual source vector witness');x[name]=unit(np.frombuffer(b,dtype='<f4'))
  groups.setdefault(seed,[]).append(dict(ref=z['ref'],role=z['role'],key=z['key'],source=z['raw_sha'],train=z['key'].startswith('train-'),vectors=x))
 # Native source transport candidate q from V29 held, not a native intervention.
 for mode in ('fixed','active','deranged'):
  for v in r['held_geometry'][mode]['receipts']:
   z=next(x for x in groups[4073]if '4073:'+x['key']==v['occurrence']);b=base64.b64decode(v['q_b64']);require(sha(b)==v['q_sha'],'exact detached transport receipt');z['vectors'][mode]=unit(np.frombuffer(b,dtype='<f4'))
 require(all(len(g)==32 and sum(x['train']for x in g)==8 and len({x['ref']for x in g})==4 for g in groups.values()),'fixed actual train/held source cohort');return raw,r,groups

def matrix(train,name,deranged=False):
 by={(x['ref'],x['role']):x['vectors'][name]for x in train};refs=sorted({x['ref']for x in train});require(len(by)==8 and len(refs)==4,'exact balanced literal TRAIN only');d=[]
 for i,r in enumerate(refs):
  rr=refs[(i+1)%4]if deranged else r;d.append(by[r,'sender']-by[rr,'recipient'])
 return np.stack(d)

def basis(d,rank):
 _,s,v=np.linalg.svd(d,full_matrices=False);require(rank<=sum(s>1e-8),'requested role rank supported');return v[:rank],s.tolist()
def apply(q,b):return unit(q-b.T@(b@q))if b is not None else unit(q)

def evaluate(rows,vec,subspace=None):
 train=[x for x in rows if x['train']];held=[x for x in rows if not x['train']];t=[apply(x['vectors'][vec],subspace)for x in train];out=[];refs=sorted({x['ref']for x in train});cent={r:unit(np.mean([q for z,q in zip(train,t)if z['ref']==r],axis=0))for r in refs}
 for x in held:
  q=apply(x['vectors'][vec],subspace);scores=[float(q@p)for p in t];pos=[s for z,s in zip(train,scores)if z['ref']==x['ref']and z['role']!=x['role']];same=[s for z,s in zip(train,scores)if z['ref']!=x['ref']and z['role']==x['role']];opp=[s for z,s in zip(train,scores)if z['ref']!=x['ref']and z['role']!=x['role']];require(len(pos)==1 and len(same)==len(opp)==3,'complete actual opposite/same-role candidate set');cs={r:float(q@v)for r,v in cent.items()};im=cs[x['ref']]-max(v for r,v in cs.items()if r!=x['ref']);allmargin=pos[0]-max(same+opp);out.append(dict(key=x['key'],raw_sha=x['source'],ref=x['ref'],role=x['role'],opposite_positive=pos[0],same_role_foreign_margin=pos[0]-max(same),opposite_role_foreign_margin=pos[0]-max(opp),all_foreign_margin=allmargin,centroid_identity_margin=im,centroid_scores=cs,nearest_scores=scores))
 return dict(n=len(out),metrics={k:dict(positive=sum(z[k]>1e-10 for z in out),median=float(np.median([z[k]for z in out])),min=float(min(z[k]for z in out)))for k in ('same_role_foreign_margin','opposite_role_foreign_margin','all_foreign_margin','centroid_identity_margin')},rows=out)

def run(p):
 raw,r,groups=load(p);out={};primary={}
 for vec in ('raw_first','raw_second'):
  fit=[x for x in groups[4051]if x['train']];db=matrix(fit,vec);ds=matrix(fit,vec,True);branches={}
  for seed in (4057,4073):
   rows=groups[seed];train=[x for x in rows if x['train']];loc=matrix(train,vec);sh=matrix(train,vec,True);z={'raw':evaluate(rows,vec)}
   for rank in (1,2,3,4):
    for tag,d in [('global',db),('global_deranged',ds),('local',loc),('local_deranged',sh)]:
     _,s,_=np.linalg.svd(d,full_matrices=False)
     if rank>sum(s>1e-8):z[f'{tag}_r{rank}']=dict(available=False,reason='rank unsupported',singular=s.tolist());continue
     b,sv=basis(d,rank);v=evaluate(rows,vec,b);v.update(available=True,rank=rank,singular=sv,projector_sha=sha(np.ascontiguousarray(b.T@b,dtype='<f8').tobytes()),fit_scope='4051 FIT train8'if tag.startswith('global')else f'{seed} local TRAIN8');z[f'{tag}_r{rank}']=v
   branches[str(seed)]=z
  # Primary is rank1 global: independent FIT->CAL->HELD. Local rank1 is
  # separate calibration-on-train implementation, not cross-seed transfer.
  for tag in ('global','local'):
   def passed(seed):
    z=branches[str(seed)];c=z[f'{tag}_r1'];s=z[f'{tag}_deranged_r1'];r0=z['raw'];
    return bool(c.get('available')and s.get('available')and c['metrics']['all_foreign_margin']['positive']>max(r0['metrics']['all_foreign_margin']['positive'],s['metrics']['all_foreign_margin']['positive'])and c['metrics']['centroid_identity_margin']['positive']>=r0['metrics']['centroid_identity_margin']['positive'])
   primary[vec+'_'+tag]=dict(cal_gate=passed(4057),held_gate=passed(4073),relative_gain_both=passed(4057)and passed(4073),native_qualified=False)
  out[vec]=branches
 out['transported_4073']={x:evaluate(groups[4073],x)for x in ('fixed','active','deranged')}
 return dict(scope='detached actual native source q retrieval; no native row/readout/knowledge/target',v29_raw_sha=sha(raw),source_prefixes=r['source_prefixes'],primary=primary,results=out,native_updates=0,release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--full',required=True,type=Path);a=p.parse_args();d=run(a.input);raw=canon(d);a.full.write_bytes(gzip.compress(raw,compresslevel=9,mtime=0));out=dict(d,results={})
 for k,v in d['results'].items():
  if k=='transported_4073':out['results'][k]={tag:{i:j for i,j in m.items()if i!='rows'}for tag,m in v.items()}
  else:out['results'][k]={seed:{tag:{i:j for i,j in m.items()if i!='rows'}for tag,m in z.items()}for seed,z in v.items()}
 out.update(raw_sha=sha(raw),gzip_sha=sha(a.full.read_bytes()));a.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps(d['primary'],sort_keys=True))
