"""Reproduce actual source marker/descriptor fit evidence and exact frozen weights."""
import json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.lattice import Field
from fixture27 import FACTORS,FIT,fit_world,train
from factor import residual,sha
rows=[];bank_rows=[]
for seed in FIT:
 banks,markers=fit_world(seed)
 data=dict(seed=seed,descriptors=[dict(factor=f,identity=k,field=v.rows,pins=p) for f,bank in banks.items() for k,(v,p) in bank.items()],markers=[dict(factor=f,label=k,field=v.rows,pins=p) for f,k,v,p in markers])
 raw=encode(data);require(len(raw)<500000,'fit evidence cap');Path(f'fit-{seed}.json').write_bytes(raw)
 decoded=json.loads(raw);rows.extend((seed,r) for r in decoded['markers']);bank_rows.extend((seed,r) for r in decoded['descriptors'])
def fld(rows):return Field(tuple((i,l,tuple(w)) for i,l,w in rows))
p={f:np.zeros(8) for f in FACTORS};n={f:np.zeros(8) for f in FACTORS};pn={f:np.zeros(8) for f in FACTORS};nn={f:np.zeros(8) for f in FACTORS};proofs=[]
for seed,r in rows:
 f=r['factor'];x=fld(r['field']);proofs.append((seed,f,r['label'],sha((r['pins'],x.rows))))
 for ss,z in bank_rows:
  if seed!=ss or z['factor']!=f:continue
  d,m=residual(x,fld(z['field']))
  if z['identity']==r['label']:p[f]+=d*m;pn[f]+=m
  else:n[f]+=d*m;nn[f]+=m
weights=[]
for f in FACTORS:
 a=p[f]/pn[f];b=n[f]/nn[f];w=np.clip((b-a)/(a+.01),.02,20.);w/=w.sum();weights.append((f,tuple(map(float,w))))
actual=json.loads(Path('theta.json').read_bytes());require(encode(weights)==encode(actual['factor_weights']) and sha(proofs)==actual['source_proof_sha'],'independent offline source fit mismatch')
result=dict(anchors=len(bank_rows),marker_examples=len(rows),anchor_proof_sha=sha(bank_rows),marker_proof_sha=sha(proofs),weights_sha=sha(weights),theta_sha=actual['theta_sha'])
Path('fit-evidence-summary.json').write_bytes(encode(result));print(result)
