import unittest,itertools,numpy as np
from certificate import solve
class TestCertificate(unittest.TestCase):
 def setUp(self):
  r=np.random.default_rng(42);self.b=tuple(r.choice([-1.,1.],(n,256)) for n in (3,4,5,3,2));self.key=(2,1,3,1,0);self.q=np.prod([b[k] for b,k in zip(self.b,self.key)],axis=0)
 def test_exact(self):
  r=solve(self.b,self.q,workspace=32768)
  self.assertEqual(r.status,'certified_proposal');self.assertEqual(r.top[0],self.key);self.assertEqual(r.examined,360);self.assertLessEqual(r.workspace_bytes,32768)
 def test_cap(self):
  r=solve(self.b,self.q,max_pairs=359)
  self.assertEqual(r.status,'refuse_budget');self.assertEqual(r.top,());self.assertEqual(r.examined,0)
 def test_ambiguity(self):
  key=(0,2,1,2,1); q=self.q+np.prod([b[k] for b,k in zip(self.b,key)],axis=0)
  r=solve(self.b,q,workspace=32768);self.assertEqual(r.status,'ambiguous');self.assertEqual(set(r.top),{self.key,key})
 def test_fixed(self):
  r=solve(self.b,self.q,workspace=32768,fixed={0:2,3:1});self.assertEqual(r.top[0],self.key);self.assertEqual(r.total,40)
 def test_against_explicit(self):
  r=solve(self.b,self.q.astype(float)+np.linspace(-.2,.3,256),workspace=32768)
  keys=list(itertools.product(*[range(len(b)) for b in self.b]))
  q=self.q.astype(float)+np.linspace(-.2,.3,256);q/=np.linalg.norm(q)*np.sqrt(256)
  s=np.array([q@np.prod([b[k] for b,k in zip(self.b,ky)],axis=0) for ky in keys])
  self.assertTrue(np.allclose(r.scores,np.sort(s)[-2:][::-1],atol=1e-12))
 def test_workspace(self):
  r=solve(self.b,self.q,workspace=1024)
  self.assertEqual(r.status,'refuse_workspace');self.assertEqual(r.top,())
if __name__=='__main__':unittest.main()
