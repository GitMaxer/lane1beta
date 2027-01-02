import numpy as np
from experiment import sketch,panel

def test_exact_sketch():
 rng=np.random.default_rng(42);d=8;w=12
 x=rng.normal(size=(4,d));y=rng.normal(size=(4,d))
 hx=rng.integers(w,size=d);hy=rng.integers(w,size=d);sx=rng.choice([-1,1],size=d);sy=rng.choice([-1,1],size=d)
 out=np.zeros((4,w))
 for i in range(d):
  for j in range(d):out[:,(hx[i]+hy[j])%w]+=sx[i]*sy[j]*x[:,i]*y[:,j]
 assert np.allclose(out,sketch(x,y,hx,hy,sx,sy,w),atol=1e-12)

def test_rank2_and_cal():
 p=panel(912,8,'lowrank',512,128,16,8)
 assert p['chosen']=='lowrank2'
 assert p['result']['lowrank2']['held']['mse']<.01
 assert p['result']['lowrank2']['held']['mse']<p['result']['linear']['held']['mse']
 assert p['result']['lowrank2']['shift']['mse']>p['result']['lowrank2']['held']['mse']

def test_additive_shift_identical():
 p=panel(919,8,'additive',512,128,16,8)
 for v in p['result'].values():assert v['held']==v['shift']

if __name__=='__main__':
 test_exact_sketch();test_rank2_and_cal();test_additive_shift_identical()
 print('3/3 tests PASS')
