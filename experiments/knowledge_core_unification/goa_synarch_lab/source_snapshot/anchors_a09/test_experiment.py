import numpy as np
from experiment import select,panel
from bounds_a08 import unit

def test_greedy_matches_brute():
 rng=np.random.default_rng(77); d=12; X=unit(rng.normal(size=(4,d))); pool=unit(rng.normal(size=(30,d))); q=unit(rng.normal(size=(1,d)))[0]
 for eps in [0,.005,.03]:
  chosen=select(X,pool,q,3,eps,'robust',rng)
  active=[]
  for idx in chosen:
   ids=[i for i in range(len(pool)) if i not in active]
   values=[]
   for i in ids:
    S=np.concatenate((X,pool[active+[i]]),axis=0)
    coeff=np.linalg.lstsq(S.T,q,rcond=None)[0]
    values.append(np.linalg.norm(q-coeff@S)+eps*np.sum(abs(coeff)))
   assert idx==ids[int(np.argmin(values))]
   active.append(idx)

def test_noiseless_same_selection():
 rng=np.random.default_rng(78); d=16; X=np.eye(d)[:4];pool=unit(rng.normal(size=(50,d)));q=unit(rng.normal(size=(1,d)))[0]
 assert select(X,pool,q,4,0,'robust',rng)==select(X,pool,q,4,0,'residual',rng)

def test_bounds_and_budget():
 for kind in ['clustered','mixed','spread']:
  r=panel(999,16,.03,kind,8,4)
  for v in r['results'].values():
   assert v['wrong']==v['bound_viol']==0
   assert v['reads']==32

if __name__=='__main__':
 test_greedy_matches_brute();test_noiseless_same_selection();test_bounds_and_budget()
 print('3/3 tests PASS')
