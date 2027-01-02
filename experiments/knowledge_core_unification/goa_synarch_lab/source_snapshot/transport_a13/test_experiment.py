import numpy as np
from experiment import choose,panel
from bounds_a08 import unit,orth

def test_operator_basis_recovery():
 rng=np.random.default_rng(42);d=32;P=orth(rng,d);B=P[:5];pool=np.r_[B,unit(rng.normal(size=(64,d)))]
 ids=choose(pool,B,5,'greedy',rng)
 assert np.linalg.norm(B-B@np.linalg.pinv(pool[ids])@pool[ids])<1e-10
 assert set(ids)==set(range(5))

def test_exact_operator_projection_score():
 v=panel(44,16,2,0,True,0,16,32,'random')['result']
 assert v['operator_shared']['cert']==16
 assert v['operator_shared']['reads']==3
 assert v['full_current']['cert']==16
 assert v['full_current']['reads']==16

def test_missing_basis_refuses_without_fake():
 v=panel(44,32,2,0,False,0,16,32,'random')['result']
 assert v['operator_shared']['cert']<16
 assert v['operator_shared']['reads']==3
 assert all(x['wrong']==x['bound_viol']==0 for x in v.values())

if __name__=='__main__':
 test_operator_basis_recovery();test_exact_operator_projection_score();test_missing_basis_refuses_without_fake()
 print('3/3 tests PASS')
