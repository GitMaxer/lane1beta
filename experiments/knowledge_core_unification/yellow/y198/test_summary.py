import numpy as np
import pytest
from qualified_read.certificate import bounds,summary_bounds as integrated_summary
from qualified_read.codec import upper_norm
from summary import summary_bounds
from experiments.knowledge_core_unification.yellow.y172.tight import bounds as archived_bounds
def compare(base,decoded,error,z,s,W,limit=128):
 wn=upper_norm(W.astype(np.float64),axis=0)
 expected=bounds(base,decoded,error,z,s,W,wn,limit=limit)
 archived=archived_bounds(base,decoded,error,z,s,W,wn,limit=limit)
 assert np.array_equal(expected.pop("bound"),archived.pop("bound"))and expected==archived
 assert summary_bounds(base,decoded,error,z,s,W,wn,limit=limit)==expected==integrated_summary(base,decoded,error,z,s,W,wn,limit=limit)
def test_random_and_ties():
 r=np.random.default_rng(4519)
 for n in (2,3,129,130,257):
  for error in (0.,.002,1.):
   b=r.normal(size=516).astype(np.float32);d=r.normal(size=516).astype(np.float32)*.01;z=b+d
   W=r.normal(size=(516,n)).astype(np.float32);s=z@W
   for lim in (0,1,128): compare(b,d,error,z,s,W,lim)
   W[:,:2]=W[:,:1];s=z@W;s[:2]=max(s)+1
   for lim in (0,1,128): compare(b,d,error,z,s,W,lim)
def test_all_weak_and_zero():
 b=np.zeros(516,np.float32);d=b.copy();W=np.zeros((516,130),np.float32);s=b@W
 for limit in (0,1,127,128):compare(b,d,0.,b,s,W,limit)
def test_nonfinite_rejection():
 b=np.zeros(516,np.float32);W=np.zeros((516,2),np.float32);s=np.full(2,np.nan,np.float32);wn=np.zeros(2,np.float64)
 for f in (bounds,summary_bounds,integrated_summary):
  with pytest.raises(ValueError):f(b,b,0.,b,s,W,wn)
