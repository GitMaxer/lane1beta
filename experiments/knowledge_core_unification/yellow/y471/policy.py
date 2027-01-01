"""Independent calibrated g horizon selection from actually observed events.
No labels/answers and no HKB writes. A forecast is NOT physical authority.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
WINDOWS=(8,16,24);TARGET=3

def _hash(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def feature(row,mode):
 p=row['pre'];chem=np.r_[p['atp'],p['ado'],p['load'],p['global_ado']].astype(float);assert chem.shape==(7,) and np.isfinite(chem).all() and np.all(chem>=0)
 if mode=='chem':return chem
 if mode!='full':raise ValueError('invalid feature')
 h=np.asarray(row['history']);assert h.shape==(8,2) and h.dtype==bool
 ctx=int(row['context']);assert 0<=ctx<4
 return np.r_[chem,h.sum(0),h[:4].sum(0),h[4:].sum(0),h[-1],np.eye(4)[ctx]].astype(float)

def target(row):
 y=np.asarray(row['counts'],float);assert y.shape==(3,2) and np.isfinite(y).all() and (np.diff(y,axis=0)>=0).all() and np.all(y>=0) and np.all(y<=np.asarray(WINDOWS)[:,None]);return y.ravel()

@dataclass(frozen=True)
class Policy:
 mode:str;mean:tuple;scale:tuple;coef:tuple;guard:float;fit_owners:tuple;cal_owners:tuple;identity:str
 def raw(self,row):
  x=feature(row,self.mode);v=np.r_[1.,(x-np.asarray(self.mean))/np.asarray(self.scale)]@np.asarray(self.coef);return v.reshape(3,2)
 def predict(self,row):
  # The chemistry constraint is independent from learned opportunity policy.
  p=row['pre'];valid=p['phase']=='awake' and min(p['atp'])>=.25 and max(*p['ado'],p['global_ado'])<=.75
  if not valid:return dict(status='chemical_refusal',zones=(None,None),horizon=None,lower=None)
  lower=np.maximum.accumulate(self.raw(row)-self.guard,axis=0);zones=tuple(next((h for h,c in zip(WINDOWS,lower[:,z]) if c>=TARGET),None) for z in range(2));return dict(status='forecast' if None not in zones else 'insufficient_calibrated_support',zones=zones,horizon=None if None in zones else max(zones),lower=lower.tolist())

def fit(fit_panels,cal_panels,mode,alpha=4.):
 # Fixed regularizer, fit only. Calibration is maximum group overestimate, not
 # advertised probabilistic guarantee (only three independent CAL owners).
 fids=tuple(p['seed'] for p in fit_panels);cids=tuple(p['seed'] for p in cal_panels)
 if len(fids)!=len(set(fids)) or len(cids)!=len(set(cids)) or set(fids)&set(cids) or not fids or not cids:raise ValueError('owner-disjoint calibration')
 if any(p['cohort']!='fit' for p in fit_panels) or any(p['cohort']!='cal' for p in cal_panels):raise ValueError('cohort mismatch')
 X=np.stack([feature(r,mode) for p in fit_panels for r in p['rows']]);Y=np.stack([target(r) for p in fit_panels for r in p['rows']]);mu=X.mean(0);sd=X.std(0);sd=np.maximum(sd,1e-3);Z=np.c_[np.ones(len(X)),(X-mu)/sd];R=np.eye(Z.shape[1])*alpha;R[0,0]=0;W=np.linalg.solve(Z.T@Z+R,Z.T@Y)
 residual=[]
 for p in cal_panels:
  residual.append(max(float(np.max(np.r_[1.,(feature(r,mode)-mu)/sd]@W-target(r))) for r in p['rows']))
 guard=max(0.,max(residual));payload=[mode,mu.tolist(),sd.tolist(),W.tolist(),guard,fids,cids];return Policy(mode,tuple(mu),tuple(sd),tuple(tuple(x) for x in W),guard,fids,cids,_hash(payload))

def fixed(row,h):
 assert h in WINDOWS
 p=row['pre'];safe=p['phase']=='awake' and min(p['atp'])>=.25 and max(*p['ado'],p['global_ado'])<=.75
 return dict(status='forecast' if safe else 'chemical_refusal',zones=(h,h) if safe else (None,None),horizon=h if safe else None)

def persistence(row):
 h=np.asarray(row['history']);need=[next((w for w in WINDOWS if int(h[:,z].sum())*(w//8)>=TARGET),None) for z in range(2)];r=fixed(row,24);r['zones']=tuple(need) if r['horizon'] else (None,None);r['horizon']=max(need) if None not in need and r['horizon'] else None;r['status']='forecast' if r['horizon'] else 'persistence_refusal';return r
