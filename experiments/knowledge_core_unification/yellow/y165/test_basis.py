import numpy as np
import pytest
from basis import Span,dense
def test_append_and_rank():
 rng=np.random.default_rng(42);h=rng.normal(size=(8,24));t=rng.normal(size=(5,24));z=rng.normal(size=24);b=Span(h)
 for k in range(6):
  r,n=b.project(h,t[:k],z);d,m=dense(np.vstack((h,t[:k])),z)
  assert n==m and np.max(np.abs(r-d))<1e-10
def test_duplicate_and_owner_change():
 h=np.eye(4);b=Span(h);z=np.ones(4)
 r,n=b.project(h,h[:1],z);assert n==4 and not r.any()
 with pytest.raises(ValueError):b.project(h.copy()*2,h[:1],z)
 with pytest.raises(ValueError):b.project(h,h[:0],z)
def test_near_rank_fallback():
 h=np.eye(4)[:2];b=Span(h);t=np.array([[1.,0.,1e-9,0.]])
 r,n=b.project(h,t,np.ones(4));d,m=dense(np.vstack((h,t)),np.ones(4))
 assert b.fallbacks==1 and n==m and np.array_equal(r,d)
def test_current_relative_rank_threshold_changes():
 h=np.array([[1.,0.,0.],[0.,1e-8,0.]])
 b=Span(h);t=np.array([[0.,0.,1e4]]);z=np.ones(3)
 r,n=b.project(h,t,z);d,m=dense(np.vstack((h,t)),z)
 assert b.fallbacks==1 and n==m==2 and np.array_equal(r,d)
def test_zero_source_and_nonfinite():
 h=np.zeros((2,3));b=Span(h);t=np.empty((0,3));z=np.ones(3)
 r,n=b.project(h,t,z);assert n==0 and np.array_equal(r,z)
 with pytest.raises(ValueError):b.project(h,t,np.array([1.,np.nan,1.]))
