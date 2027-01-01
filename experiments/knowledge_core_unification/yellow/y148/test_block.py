import itertools,unittest
import numpy as np
from block_calibrate import margins,choose
class TestBlock(unittest.TestCase):
 def test_all_rivals_boundaries_and_ties(self):
  rng=np.random.default_rng(42);W=rng.normal(size=(5,19)).astype(np.float32);W[:,18]=W[:,0]
  Q=rng.normal(size=(4,5));parts=(rng.normal(size=Q.shape),rng.normal(size=Q.shape));y=np.array([0,5,11,18]);G=list(itertools.product((0.,.5,1.),repeat=2))
  def exact(g):
   a=(Q+g[0]*parts[0]+g[1]*parts[1])@W.astype(np.float64);t=a[np.arange(4),y].copy();a[np.arange(4),y]=-np.inf;return t-a.max(1)
  ref=np.stack([exact(g)for g in G])
  for b in (1,5,7,19,32):
   np.testing.assert_allclose(margins(W,Q,parts,G,y,block=b),ref,atol=1e-12)
 def test_invalid_inputs(self):
  Q=np.ones((1,2));W=np.ones((2,3));part=(Q,);G=[(0.,),(1.,)]
  for y,b in [(np.array([-1]),1),(np.array([3]),1),(np.array([1]),0),(np.array([1]),9000)]:
   with self.assertRaises(ValueError):margins(W,Q,part,G,y,block=b)
  W[0,2]=np.nan
  with self.assertRaises(ValueError):margins(W,Q,part,G,np.array([1]),block=1)
 def test_abstain_and_stable_tie(self):
  parts=(np.array([[1.,0.],[1.,0.]]),);G=[(0.,),(.5,),(1.,)]
  M=np.array([[0.,0.],[1.,.00005],[1.,.00007]])
  np.testing.assert_array_equal(choose(M,G,parts),[1,0])
if __name__=="__main__":unittest.main()
