"""No route/answer labels: fit only typed paired observed source fields."""
import itertools,math
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from experiments.knowledge_core_unification.hkb.contract import require
from world import FACETS
from factor import sha
IDS={i:j for j,i in enumerate(FACETS)};N=len(FACETS);D=3*N;RIDGE=.001;BLOCK_PENALTY=.0005;RANK_RATIO=.001
ARMS=('sparse','orthogonal','dense_ridge','identity','global_sparse','shuffled_sparse','local_permutation','raw_exemplar')
LEARNED=ARMS[:6]
def feature(l,z):
 w=np.asarray(z,float);return np.array((float(l)/63-.5,(w[0]-w[1])/math.sqrt(2),(w[0]+w[1]-2*w[2])/math.sqrt(6)),float)
def encode_field(f):
 out=np.full((N,3),np.nan)
 for i,l,z in f.rows:
  require(i in IDS,'foreign transfer facet');out[IDS[i]]=feature(l,z)
 return out
def rank_guard(x):
 z=x-x.mean(axis=0);s=np.linalg.svd(z,compute_uv=False);require(len(s)==x.shape[1] and s[0]>0 and s[-1]/s[0]>=RANK_RATIO,'unqualified fit support rank/unseen subspace');return float(s[-1]/s[0])
def mat(rows):return np.stack([encode_field(r[0]).ravel() for r in rows]),np.stack([encode_field(r[1]).ravel() for r in rows])
def fit_sparse(rows):
 X,Y=mat(rows);require(np.isfinite(X).all() and np.isfinite(Y).all(),'fit source pair incomplete');rank=rank_guard(X);parts=[]
 for j in range(N):
  yy=Y[:,3*j:3*j+3];best=None
  for blocks in itertools.chain(((k,) for k in range(N)),itertools.combinations(range(N),2)):
   cols=[3*k+d for k in blocks for d in range(3)];xx=X[:,cols];r=rank_guard(xx);mx=xx.mean(axis=0);my=yy.mean(axis=0);z=xx-mx;W=np.linalg.solve(z.T@z+RIDGE*np.eye(len(cols)),z.T@(yy-my));bias=my-mx@W;err=float(np.mean((xx@W+bias-yy)**2));score=err+BLOCK_PENALTY*len(blocks);key=(round(score,12),tuple(blocks))
   if best is None or key<best[0]:best=(key,dict(out=j,blocks=tuple(blocks),W=tuple(tuple(map(float,x)) for x in W),bias=tuple(map(float,bias)),rank_ratio=r,train_mse=err))
  parts.append(best[1])
 return dict(kind='sparse',parts=tuple(parts),rank_ratio=rank,fit_examples=len(rows),parameter_count=sum(len(p['blocks'])*9+3 for p in parts))
def fit_dense(rows,kind):
 X,Y=mat(rows);require(np.isfinite(X).all() and np.isfinite(Y).all(),'fit source pair incomplete');rank=rank_guard(X);mx=X.mean(axis=0);my=Y.mean(axis=0);x=X-mx;y=Y-my;C=x.T@y
 if kind=='orthogonal':
  U,s,V=np.linalg.svd(C,full_matrices=False);require(s[0]>0 and s[-1]/s[0]>=RANK_RATIO,'unqualified Procrustes cross-covariance rank');W=U@V;cross=float(s[-1]/s[0])
 else:require(kind=='dense_ridge','unknown dense operator');W=np.linalg.solve(x.T@x+RIDGE*np.eye(D),C);cross=None
 bias=my-mx@W
 return dict(kind=kind,W=tuple(tuple(map(float,z)) for z in W),bias=tuple(map(float,bias)),rank_ratio=rank,cross_rank_ratio=cross,fit_examples=len(rows),parameter_count=D*D+D,train_mse=float(np.mean((X@W+bias-Y)**2)))
def identity():
 return dict(kind='sparse',parts=tuple(dict(out=j,blocks=(j,),W=tuple(tuple(map(float,x)) for x in np.eye(3)),bias=(0.,0.,0.)) for j in range(N)),parameter_count=0)
def fit_models(rows_by_type):
 require(len(rows_by_type)==3 and len(set(map(len,rows_by_type)))==1,'balanced actual typed source fit')
 typed={arm:tuple((fit_sparse(rows) if arm=='sparse' else fit_dense(rows,arm)) for rows in rows_by_type) for arm in ('sparse','orthogonal','dense_ridge')};allrows=[r for rows in rows_by_type for r in rows];pool=fit_sparse(allrows);rng=np.random.default_rng(804888);ix=rng.permutation(len(allrows));n=len(rows_by_type[0]);shuffle=tuple(fit_sparse([allrows[i] for i in ix[j*n:(j+1)*n]]) for j in range(3))
 return typed|dict(identity=(identity(),)*3,global_sparse=(pool,)*3,shuffled_sparse=shuffle)
def local_permutation(before,after):
 x={IDS[i]:(l,z) for i,l,z in before.rows};y={IDS[i]:(l,z) for i,l,z in after.rows};src=sorted(x);dst=sorted(y);entries=[]
 if not src or not dst:return dict(kind='local_permutation',entries=())
 cost=np.zeros((len(dst),len(src)));perms={}
 for j,d in enumerate(dst):
  yl,yz=y[d];v=feature(yl,yz)
  for k,o in enumerate(src):
   xl,xz=x[o];opts=[]
   for perm in itertools.permutations(range(3)):u=feature(xl,np.asarray(xz)[list(perm)]);opts.append((float(np.mean((u-v)**2)),perm))
   m=min(opts);cost[j,k]=m[0];perms[j,k]=m[1]
 rr,cc=linear_sum_assignment(cost)
 for j,k in zip(rr,cc):entries.append((dst[j],src[k],perms[j,k]))
 return dict(kind='local_permutation',entries=tuple(entries),parameter_count=len(entries)*4)
def predict(model,before):
 x=encode_field(before);out=np.full((N,3),np.nan);kind=model['kind']
 if kind=='sparse':
  for p in model['parts']:
   v=x[list(p['blocks'])].ravel()
   if np.isfinite(v).all():out[p['out']]=v@np.asarray(p['W'])+np.asarray(p['bias'])
 elif kind in ('orthogonal','dense_ridge'):
  if np.isfinite(x).all():out=(x.ravel()@np.asarray(model['W'])+np.asarray(model['bias'])).reshape(N,3)
 elif kind=='local_permutation':
  raw={IDS[i]:(l,z) for i,l,z in before.rows}
  for out_i,in_i,perm in model['entries']:
   if in_i in raw:
    l,z=raw[in_i];out[out_i]=feature(l,np.asarray(z)[list(perm)])
 elif kind=='raw_exemplar':out=np.array(model['features'],float)
 else:raise ValueError('unknown transfer operator')
 return out
def predictions(arm,models,types,before,exemplars):
 if arm in LEARNED:return tuple(predict(models[arm][i],before) for i in types)
 if arm=='local_permutation':return tuple(predict(local_permutation(x,y),before) for x,y in exemplars)
 if arm=='raw_exemplar':return tuple(encode_field(y) for x,y in exemplars)
 raise ValueError('unknown transfer comparison')
def residuals(preds,before,after):
 require(type(preds)is tuple and len(preds)>=2 and all(p.shape==(N,3) for p in preds),'typed complete transfer alternatives')
 x=encode_field(before);y=encode_field(after);before_mask=np.isfinite(x).all(axis=1);after_mask=np.isfinite(y).all(axis=1);common=after_mask.copy()
 for p in preds:common &= np.isfinite(p).all(axis=1)
 ix=np.flatnonzero(common);cover=float(len(ix)/sum(after_mask)) if sum(after_mask) else 0.
 base=dict(common=tuple(map(int,ix)),coverage=cover,before_facets=int(sum(before_mask)),after_facets=int(sum(after_mask)))
 if sum(before_mask)<5 or sum(after_mask)<5 or len(ix)<3 or cover<.5:return base|dict(costs=None)
 cost=tuple(round(math.fsum((float(v)-float(z))**2 for v,z in zip(p[ix].ravel(),y[ix].ravel()))/(3*len(ix)),12) for p in preds)
 return base|dict(costs=cost)
def calibrate(models,cal_by_type):
 require(len(cal_by_type)==3 and len(set(map(len,cal_by_type)))==1,'balanced actual source calibration')
 out={}
 for arm in ARMS:
  errs=[];n=0
  for t,rows in enumerate(cal_by_type):
   for j,(before,after) in enumerate(rows):
    donor=tuple(cal_by_type[u][(j+1)%len(rows)] for u in range(3));require(donor[t] is not rows[j],'cal donor equals evaluated source pair')
    res=residuals(predictions(arm,models,(0,1,2),before,donor),before,after)
    if res['costs'] is not None:errs.append(res['costs'][t]);n+=1
  threshold=min(.025,max(errs)+.002) if errs else None;out[arm]=dict(supported=n,total=3*len(cal_by_type[0]),threshold=threshold,margin=max(.012,2*threshold) if threshold is not None else None,max_cal_error=max(errs) if errs else None,median_cal_error=float(np.median(errs)) if errs else None)
 return out
def select(keys,res,policy):
 if res['costs'] is None or policy['threshold'] is None:return dict(status='insufficient_common_support',preferred=None,rank=())
 rank=tuple(sorted(zip(keys,res['costs']),key=lambda z:(z[1],z[0])));first=rank[0];second=rank[1];margin=round(second[1]-first[1],12)
 if first[1]>policy['threshold']:status='residual_abstain'
 elif margin<policy['margin']:status='ambiguous_transfer'
 else:status='proposal_only'
 return dict(status=status,preferred=first[0] if status=='proposal_only' else None,rank=rank,margin=margin)
