import numpy as np
from transport import fit_predict

def test_exact_common_translation():
 rng=np.random.default_rng(42);x=rng.normal(size=(27,13));q=rng.normal(size=(9,13));d=rng.normal(size=13);y=x+d
 for mode in ("translation","ridge-0.01","ridge-0.1","ridge-1"):
  np.testing.assert_allclose(fit_predict(x,y,q,mode),q+d,atol=1e-12,rtol=0)
 np.testing.assert_array_equal(fit_predict(x,y,q,"identity"),q)

def test_lowrank_residual_predicts_disjoint_queries():
 rng=np.random.default_rng(43);x=rng.normal(size=(27,9));q=rng.normal(size=(9,9));u=rng.normal(size=9);v=rng.normal(size=9);d=rng.normal(size=9);y=x+np.outer(x@u,v)+d;truth=q+np.outer(q@u,v)+d
 p=fit_predict(x,y,q,"ridge-0.01");assert np.linalg.norm(p-truth)<np.linalg.norm(fit_predict(x,y,q,"translation")-truth)*.1
