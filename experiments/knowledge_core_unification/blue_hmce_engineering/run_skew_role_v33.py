#!/usr/bin/env python3
import argparse,base64,gzip,json
from pathlib import Path
import numpy as np
from skew_role_operator_v33 import OperatorChart,MODES,geometry_check
from local_identity_geometry_v29 import Registry,Observation,unit
from run_local_role_binding_v32 import metrics
from typed_geometry import sha,canon,require

def run(p):
 raw=gzip.decompress(p.read_bytes());r=json.loads(raw);rows=r['source_records'];reg=Registry(tuple(sorted(set(x['ref']for x in rows))),512);a=OperatorChart(reg);groups={}
 for seed,split in [(4051,'fit'),(4057,'cal'),(4073,'heldout')]:
  obs=[Observation(x['ref'],x['role'],x['raw_sha'],x['occurrence'],split,0,base64.b64decode(x['input']['b64']))for x in rows if x['seed']==seed];require(len(obs)==32,'actual pristine source q balanced');groups[seed]=obs
 f=a.fit(groups[4051],groups[4057]);h=a.held_alignment(groups[4073]);out={}
 for seed in groups:
  z=[x for x in rows if x['seed']==seed];q=[np.frombuffer(o.q,dtype='<f4').copy()for o in groups[seed]];m={}
  for mode in ('raw',*MODES):
   yy=[];log=[]
   for x,v in zip(z,q):
    y,k=(v,dict(angle=0))if mode=='raw'else a.transport(v,x['ref'],x['role'],mode);yy.append(y);log.append(dict(key=x['key'],q_b64=base64.b64encode(y.tobytes()).decode(),q_sha=sha(y.tobytes()),meta=k))
   m[mode]=dict(metrics(z,yy),receipts=log)
  out[str(seed)]=m
 # Structural 512 anchors from new explicit roster; apply same FIXED or
 # FIT-adapted operator, never learned identities; test invertibility exactly.
 sr=Registry(tuple('J%04d'%i for i in range(512)),512);s=OperatorChart(sr);s.adaptive=a.adaptive;s.deranged=a.deranged;s.qualification=a.qualification;anchors=np.stack([sr.identity(x)for x in sr._ids]);orig=anchors@anchors.T;scale={}
 for mode in ('fixed','adaptive_hypothesis','deranged'):
  j=s.matrix(mode);hh=np.stack([s.direction(x,role,mode)for x in sr._ids for role in ('sender','recipient')]);m=hh@hh.T;idx=np.triu_indices(1024,1);valid=idx[0]//2!=idx[1]//2;v=m[idx][valid];pair=np.sum(hh[::2]*hh[1::2],axis=1);err=max(float(np.max(np.abs(hh[::2]@hh[::2].T-orig))),float(np.max(np.abs(hh[1::2]@hh[1::2].T-orig))));inverse=max(float(np.max(np.abs(s.unbind_internal(hh[2*i+(role=='recipient')],role,mode)-anchors[i])))for i in range(512)for role in ('sender','recipient'));require(err<1e-10 and inverse<1e-10 and np.max(np.abs(pair-.5))<1e-10,'reversible internal role rotation and within-role isometry');scale[mode]=dict(cross_pairs=len(v),p99=float(np.quantile(v,.99)),max=float(v.max()),above_08=int((v>.8).sum()),within_role_isometry_max_abs=err,inverse_max_abs=inverse,paired_role_cosine=[float(pair.min()),float(pair.max())],operator=geometry_check(j))
 return dict(scope='actual pristine source vectors detached and structural role operator; no native output/target/owner',v29_raw_sha=sha(raw),fit_cal=f,held=h,cohorts=out,scale=scale,operator_payloads={k:dict(shape=[64,64],dtype='float64',bytes_b64=base64.b64encode(j.astype('<f8').tobytes()).decode(),sha256=sha(j.astype('<f8').tobytes()))for k,j in [('fixed',a.fixed),('adaptive',a.adaptive),('deranged',a.deranged)]},native_updates=0,release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--full',required=True,type=Path);a=p.parse_args();d=run(a.source);raw=canon(d);a.full.write_bytes(gzip.compress(raw,compresslevel=9,mtime=0));out={k:v for k,v in d.items()if k not in ('cohorts','operator_payloads')};out['cohorts']={s:{m:{k:v for k,v in z.items()if k not in ('rows','receipts')}for m,z in x.items()}for s,x in d['cohorts'].items()};out.update(raw_sha=sha(raw),gzip_sha=sha(a.full.read_bytes()));a.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(fit_cal=d['fit_cal'],held=d['held'],scale=d['scale']),sort_keys=True))
