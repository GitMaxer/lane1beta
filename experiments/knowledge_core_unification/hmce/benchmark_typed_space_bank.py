"""Fixed synthetic type-first discovery control; supplied labels, no native owner."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .geometry import unit
from .discovery import Trace
from .operators import SpaceGraph
from .typed_space_bank import TypedSpaceBank,TypedTrace
SEEDS=(4297,4327,4337)
def data(seed,law):
 rng=np.random.default_rng(seed);q=np.linalg.qr(rng.normal(size=(64,64)))[0];rot=np.stack([np.linalg.qr(rng.normal(size=(3,3)))[0]for _ in range(6)]);ret=[];i=0
 for n in (48,24,48):
  split=[]
  for k,delta in enumerate((1,-1)):
   for start in rng.permutation(np.arange(n)%6):
    c=int(start);z=unit3(rng.normal(size=3));xs=[]
    for t in range(3):
     xs.append(unit(q[:,c]+.36*q[:,6:9]@z+.0018*rng.normal(size=64)));z0=unit3(rng.normal(size=3));z=z0 if law=='independent_content' else (rot[c] if delta==1 else rot[(c-1)%6].T)@z;c=(c+delta)%6
    split.append(TypedTrace(str(k),Trace(f's{seed}-e{i}',tuple(xs))));i+=1
  ret.append(tuple(split))
 return ret
def unit3(z):return z/np.linalg.norm(z)
def run(seed,law):
 fit,cal,hold=data(seed,law);rng=np.random.default_rng(seed+991)
 # Equal total source episodes, same operator policies. Random type sham keeps
 # exactly the same per-partition counts at each split, no target-aware fitting.
 def sham(rows):
  labels=rng.permutation([r.category for r in rows]);return tuple(TypedTrace(str(k),r.trace)for k,r in zip(labels,rows))
 sf,sc,sh=map(sham,(fit,cal,hold));typed=TypedSpaceBank(fit,cal);random=TypedSpaceBank(sf,sc);flat=SpaceGraph(tuple(r.trace for r in fit),tuple(r.trace for r in cal),neighborhood=True,shared=True,quadratic=True,consistent=True)
 out={};details={}
 for mode in ('flat','typed','sham'):
  rows=[]
  for i,r in enumerate(hold):
   x=r.trace.signals[0]
   for steps in (1,2):
    p=flat.predict(x,steps) if mode=='flat' else (typed if mode=='typed' else random).predict(r.category if mode=='typed' else sh[i].category,x,steps)
    y=r.trace.signals[steps];cos=None if p.vector is None else float(np.clip(p.vector@y,-1,1));rows.append(dict(group=r.trace.group,steps=steps,status=p.status,cos=cos))
  out[mode]={str(s):dict(total=len([r for r in rows if r['steps']==s]),accepted=sum(r['steps']==s and r['cos']is not None for r in rows),cos_ge_095=sum(r['steps']==s and r['cos']is not None and r['cos']>=.95 for r in rows),mean_all=float(np.mean([r['cos'] if r['cos']is not None else -1 for r in rows if r['steps']==s])))for s in(1,2)};details[mode]=rows
 return dict(seed=seed,law=law,fit=len(fit),cal=len(cal),hold=len(hold),spaces={'flat':len(flat.book.spaces),'typed':typed.spaces,'sham':random.spaces},links={'flat':len(flat.links),'typed':typed.links,'sham':random.links},metrics=out,rows=details,unqualified_refused=all(typed.predict('unknown',r.trace.signals[0]).vector is None for r in hold))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[run(s,l)for s in SEEDS for l in('structured','independent_content')];a.out.write_text(json.dumps(dict(scope='synthetic observed type memberships, identical total input episodes; per-type capacity increases, equal-capacity random type control',seeds=SEEDS,rows=rows),indent=2)+'\n');print([(r['seed'],r['law'],r['spaces'],r['metrics'])for r in rows])
