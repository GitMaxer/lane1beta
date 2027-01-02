"""Research-only CA3->EC novelty predictor, fit on actual observed populations."""
import torch
def features(ca3):
 x=ca3.detach().double().flatten()
 if x.numel()==0 or not torch.isfinite(x).all():raise ValueError('invalid native CA3 population')
 return torch.cat((2*x-1,torch.ones(1,dtype=x.dtype,device=x.device)))
def fit(rows,ridge=.1):
 if not rows or ridge<=0:raise ValueError('invalid calibration')
 x=torch.stack([features(torch.tensor(r['ca3'])) for r in rows]);y=torch.stack([torch.tensor(r['ec'],dtype=torch.float64).flatten() for r in rows])
 # Dual ridge, n observed samples < features. No direct EC in predictors.
 reg=torch.eye(len(x),dtype=x.dtype)*ridge
 return x.T@torch.linalg.solve(x@x.T+reg,y)
def residual(w,ca3,ec):
 x=features(torch.tensor(ca3));y=torch.tensor(ec,dtype=torch.float64).flatten()
 p=x@w
 return float((p-y).square().mean())
def threshold(values):
 if not values:raise ValueError('empty calibration')
 # Conservative upper 95th percentile of known calibration only, nearest rank.
 import math
 s=sorted(values)
 return s[min(len(s)-1,math.ceil(.95*len(s))-1)]
