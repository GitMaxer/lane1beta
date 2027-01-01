import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y547.search import orientation,search,OFFSETS,DRIFT

def test_first_passing_exact_null():
 rng=np.random.default_rng(42);D=torch.from_numpy(rng.normal(size=(8,17)).astype('f4')*.1);A=D.clone();C=D.clone();C[:,[1,2]]+=torch.from_numpy(rng.normal(size=(8,2)).astype('f4')*.01);X=rng.normal(size=(3,8)).astype('f4')
 S,rs=search(A,D,C,X,[1,2],55,1.,1.);assert S is not None and rs[-1]['admitted'] and rs[-1]['raw_max_drift']<=DRIFT and rs[-1]['offset']==1 and rs[-1]['ideal_gram_error']<1e-12
 S2,r2=search(A,D,C,X,[1,2],55,1.,1.);assert torch.equal(S,S2) and rs==r2

def test_finite_failure_no_budget_escape():
 rng=np.random.default_rng(2);D=torch.zeros(8,4);A=D.clone();C=D.clone();C[:,[1,2]]=torch.from_numpy(rng.normal(size=(8,2)).astype('f4'));X=rng.normal(size=(3,8)).astype('f4');S,rs=search(A,D,C,X,[1,2],55,0.,0.);assert S is None and len(rs)==len(OFFSETS)==32 and all(not r['admitted'] for r in rs)
