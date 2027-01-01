import numpy as np
import pytest
from scipy.optimize import minimize
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve

def oracle(W,X,y,margin):
 d,v=W.shape;n=len(y);A=[];rhs=[];s=X@W
 for i,t in enumerate(y):
  for j in range(v):
   if j==t:continue
   a=np.zeros((d,v));a[:,t]=X[i];a[:,j]=-X[i];A.append(a.ravel());rhs.append(margin-s[i,t]+s[i,j])
 A=np.asarray(A);rhs=np.asarray(rhs);r=minimize(lambda q:.5*q@q,np.zeros(d*v),jac=lambda q:q,constraints=[dict(type='ineq',fun=lambda q:A@q-rhs,jac=lambda q:A)],method='SLSQP',options={'ftol':1e-12,'maxiter':1000});assert r.success;return np.linalg.norm(r.x)

def test_independent_oracle():
 for seed in range(10):
  rng=np.random.default_rng(seed);W=rng.normal(size=(4,6));X=rng.normal(size=(3,4));y=np.array([0,2,4]);ideal=oracle(W,X,y,.020002)
  for order in ['forward','reverse','shuffled']:
   a=solve(W,X,y,cap=100.,qualified=True,order=order,seed=seed);assert a.status=='fit_only_candidate';assert a.lower<=ideal+1e-8;assert abs(a.norm-ideal)<1e-4;assert a.margin>=.02

def test_cap_and_collision():
 W=np.zeros((3,4));X=np.array([[1.,0,0],[1.,0,0]])
 r=solve(W,X,[0,1],cap=.1,qualified=True);assert r.reason=='guarded_dual_lower_exceeds_cap';assert r.lower>.1
 r=solve(W,X,[0,1],cap=100,qualified=True,max_sweeps=2);assert r.reason=='iteration_limit_not_infeasibility'

def test_qualification_and_no_update():
 W=np.eye(2);X=np.eye(2);assert solve(W,X,[0,1],cap=0,qualified=False).reason=='missing_qualified_current_observations';r=solve(W,X,[0,1],cap=0,qualified=True);assert r.status=='fit_only_candidate' and not r.columns and r.norm==0
 assert solve(W,np.zeros_like(X),[0,1],cap=1,qualified=True).reason=='absent_or_degenerate_observation'

def test_all_vocabulary_competitor():
 W=np.zeros((3,9),dtype='f4');W[0,8]=1;X=np.array([[1.,0,0]]);r=solve(W,X,[1],cap=1,qualified=True);assert r.status=='fit_only_candidate' and set(r.columns)=={1,8};assert r.margin>=.02

def test_bad_data():
 with pytest.raises(ValueError):solve(np.eye(2),np.array([[np.nan,1]]),[0],cap=1,qualified=True)

 with pytest.raises(ValueError):solve(np.eye(2),np.eye(2),[0.1,1.0],cap=1,qualified=True)
 with pytest.raises(ValueError):solve(np.eye(2),np.eye(2),[0,1],cap=1,qualified="yes")

def test_exact_cached_vocabulary_envelope():
 for seed in range(10):
  rng=np.random.default_rng(seed);W=rng.normal(size=(4,13)).astype('f4'); X=rng.normal(size=(3,4));y=[0,5,11];a=solve(W,X,y,cap=100,qualified=True);b=solve(W,X,y,cap=100,qualified=True,audit_mode='cached');assert a.status==b.status=='fit_only_candidate';assert a.columns==b.columns and np.array_equal(a.candidate,b.candidate) and a.updates==b.updates and a.lower==b.lower

def test_verified_native_and_incomplete_summary():
 import json
 from pathlib import Path
 p=Path(__file__).parent;a=json.loads((p/'audit_27901.json').read_text());assert a['status']=='complete' and a['represented_norm']<=a['stock_cap']
 for mode,n in [('prior_B',3),('stock_C',0),('margin_repair',6),('matched_sham',2)]:assert sum(r['correct'] and r['natural_eos'] and bool(r['output']) for r in a['arms'][mode])==n
 b=json.loads((p/'audit_27701.json').read_text());assert 'margin_repair' not in b['arms']
