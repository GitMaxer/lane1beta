import numpy as np
from experiment import fit_als,predict,panel

def test_exact_rank2_recovery():
 rng=np.random.default_rng(42);d=12;x=rng.normal(size=(1024,d));y=rng.normal(size=(1024,d))
 U=rng.normal(size=(d,2));V=rng.normal(size=(d,2));w=rng.normal(size=2*d)
 t=np.c_[x,y]@w+np.sum((x@U)*(y@V),axis=1)
 p=fit_als(x,y,t,2,6,42,'moments')
 assert np.mean((predict(p,x,y)-t)**2)<1e-4
 assert p[1].shape==p[2].shape==(d,2)

def test_reproducibility():
 a=panel(901,16,'lowrank',512,16,8,6,False)
 b=panel(901,16,'lowrank',512,16,8,6,False)
 for m in a['result']:
  for k in ['mse','top1','history']:assert a['result'][m][k]==b['result'][m][k]

def test_no_dense_design_in_als():
 import experiment
 r=experiment.panel(902,32,'lowrank',512,16,8,6,False)
 assert 'full' not in r['result']
 for m in ['moments1','moments6','random1','random6']:assert r['result'][m]['workspace_ncols']==128

if __name__=='__main__':
 test_exact_rank2_recovery();test_reproducibility();test_no_dense_design_in_als()
 print('3/3 tests PASS')
