#!/usr/bin/env python3
"""Fixed local role vs global and source cue, actual source q only detached."""
import argparse,base64,gzip,json,hashlib
from pathlib import Path
from itertools import combinations
import numpy as np
from local_role_binding_v32 import LocalChart,MODES
from local_identity_geometry_v29 import Observation,Registry,unit,project,ANGLE
from typed_geometry import require,canon,sha

def asvec(b):return np.frombuffer(b,dtype='<f4').copy()
def source_anchor(key):
 b=hashlib.sha256(json.dumps(key,separators=(',',':'),ensure_ascii=True).encode()).digest();return (2*np.unpackbits(np.frombuffer(b,dtype=np.uint8))[:64].astype(np.float64)-1)/8

def source_cue(q,key):
 u=unit(q);t=project(source_anchor(key),u);return (np.linalg.norm(q.astype(np.float64))*(np.cos(ANGLE)*u+np.sin(ANGLE)*t)).astype('<f4')

def extract(path,meta,seed):
 arm='M0-source_cue'if seed==4073 else 'source_cue';out={};h=hashlib.sha256();n=0
 with path.open('rb') as f:
  while n<meta['prefix_bytes']:
   l=f.readline();h.update(l);n+=len(l);x=json.loads(l)
   if x.get('stage')=='panel'and x.get('arm')==arm and x.get('tag')=='pre'and x['split']!='negative':
    z=next(y for y in x['geometry']if y['stage']=='source_transport');b=base64.b64decode(z['delivered']['b64']);require(sha(b)==z['delivered']['sha256'],'exact actual delivered source cue');out[x['key']]=b
 require(n==meta['prefix_bytes']and h.hexdigest()==meta['prefix_sha']and len(out)==32,'exact source donor prefix witness');return out

def metrics(rows,q):
 train=[i for i,x in enumerate(rows)if x['key'].startswith('train-')];held=[i for i in range(len(rows))if i not in train];require(len(train)==8 and len(held)==24,'fixed raw source splits');z=[unit(a)for a in q];refs=sorted({x['ref']for x in rows});cent={r:unit(np.mean([z[i]for i in train if rows[i]['ref']==r],axis=0))for r in refs};obs=[]
 for i in held:
  row=rows[i];s=[float(z[i]@z[j])for j in train];same=[sc for j,sc in zip(train,s)if (rows[j]['ref'],rows[j]['role'])==(row['ref'],row['role'])];others=[sc for j,sc in zip(train,s)if (rows[j]['ref'],rows[j]['role'])!=(row['ref'],row['role'])];require(len(same)==1 and len(others)==7,'held role-key retrieval');cs={r:float(z[i]@c)for r,c in cent.items()};obs.append(dict(key=row['key'],role_key_margin=same[0]-max(others),identity_centroid_margin=cs[row['ref']]-max(v for r,v in cs.items()if r!=row['ref'])))
 pair={}
 for i,j in combinations(range(len(rows)),2):
  a,b=rows[i],rows[j];k=('same'if a['ref']==b['ref']else 'other')+'_ref_'+('same'if a['role']==b['role']else 'other')+'_role';pair.setdefault(k,[]).append(float(z[i]@z[j]))
 return dict(n=len(obs),role_key_positive=sum(x['role_key_margin']>1e-10 for x in obs),identity_centroid_positive=sum(x['identity_centroid_margin']>1e-10 for x in obs),role_key_median=float(np.median([x['role_key_margin']for x in obs])),identity_centroid_median=float(np.median([x['identity_centroid_margin']for x in obs])),pair_medians={k:float(np.median(v))for k,v in pair.items()},rows=obs)

def stress():
 r=Registry(tuple('S%04d'%i for i in range(512)),512);c=LocalChart(r);out={}
 for mode in ('global_fixed','local_fixed'):
  z=np.stack([c.direction(x,p,mode)for x in r._ids for p in ('sender','recipient')]);m=z@z.T;idx=np.triu_indices(1024,1);valid=idx[0]//2!=idx[1]//2;a=m[idx][valid];pair=np.sum(z[::2]*z[1::2],axis=1);require(np.max(np.abs(pair-.5))<1e-10,'stable identity paired role cosine');out[mode]=dict(cross_pairs=len(a),p99=float(np.quantile(a,.99)),max=float(a.max()),above_08=int((a>.8).sum()),role_pair_cosine=[float(pair.min()),float(pair.max())])
 return out

def run(p,paths):
 raw=gzip.decompress(p.read_bytes());r=json.loads(raw);allout={};full=[]
 for seed,meta,path in zip((4051,4057,4073),r['source_prefixes'],paths):
  rows=[x for x in r['source_records']if x['seed']==seed];actual=extract(path,meta,seed);reg=Registry(tuple(sorted(set(x['ref']for x in rows))),512);c=LocalChart(reg);fit=[]
  for x in rows:
   if x['key'].startswith('train-'):fit.append(Observation(x['ref'],x['role'],x['raw_sha'],x['occurrence'],'fit',0,base64.b64decode(x['input']['b64'])))
  fitr=c.fit(fit);qs=[asvec(base64.b64decode(x['input']['b64']))for x in rows];res={};receipt={}
  for mode in ('raw','actual_source_cue',*MODES):
   y=[];rec=[]
   for q,x in zip(qs,rows):
    if mode=='raw':a=q;m=dict(angle=0.)
    elif mode=='actual_source_cue':
     # Recompute only as independent byte witness; actual bytes used below.
     b=actual[x['key']];a=asvec(b);v=source_cue(q,tuple(x['source_witness']['key']));require(v.tobytes()==b,'exact actual source cue algorithm witness');m=dict(angle=.35)
    else:a,m=c.transport(q,x['ref'],x['role'],mode)
    y.append(a);rec.append(dict(key=x['key'],q_b64=base64.b64encode(a.tobytes()).decode(),q_sha=sha(a.tobytes()),meta=m))
   res[mode]=metrics(rows,y);receipt[mode]=rec
  allout[str(seed)]=dict(fit=fitr,metrics=res,receipt=receipt)
 return dict(scope='actual pristine source q geometry detached; local role source supplied by literal, no native output/teacher',v29_raw_sha=sha(raw),source_prefixes=r['source_prefixes'],cohorts=allout,structural_scale=stress(),native_updates=0,release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--inputs',nargs=3,required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--full',required=True,type=Path);a=p.parse_args();d=run(a.source,a.inputs);raw=canon(d);a.full.write_bytes(gzip.compress(raw,compresslevel=9,mtime=0));out=dict(d,cohorts={s:dict(fit=x['fit'],metrics={k:{i:v for i,v in m.items()if i!='rows'}for k,m in x['metrics'].items()})for s,x in d['cohorts'].items()},raw_sha=sha(raw),gzip_sha=sha(a.full.read_bytes()));a.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps({s:{k:(v['role_key_positive'],v['identity_centroid_positive'],v['role_key_median'])for k,v in x['metrics'].items()}for s,x in d['cohorts'].items()},sort_keys=True))
