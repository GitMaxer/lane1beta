import unittest
import numpy as np
from sparse_rehearsal import Candidate,choose,top_prefix,sparse_margin,margins
class Test(unittest.TestCase):
 def test_exact_random_ties_and_all(self):
  r=np.random.default_rng(42)
  for v in(2,7,128):
   for k in(0,1,v//2,v):
    s=r.integers(-2,3,(9,v)).astype(float);y=r.integers(0,v,9);c=np.sort(r.choice(v,k,replace=False));d=r.integers(-4,5,(9,k)).astype(float);q=s.copy();q[:,c]+=d;np.testing.assert_array_equal(sparse_margin(s,y,c,d,top_prefix(s,k)),margins(q,y))
 def test_greedy_ties_current(self):
  r=np.random.default_rng(99);s=r.integers(-2,3,(12,33)).astype(float);y=r.integers(0,33,12);p='1'*64;cs=[]
  for i in range(8):
   c=np.sort(r.choice(33,i+1,replace=False));cs.append(Candidate(str(i),i%2,p,c,r.integers(-3,4,(12,len(c))).astype(float)))
  current={c.source:p for c in cs};a=choose(s,y,cs,current);self.assertEqual(a,choose(s,y,cs,current,mode='dense'));self.assertFalse(a['execution_permitted']);current['0']='0'*64
  with self.assertRaises(ValueError):choose(s,y,cs,current)
 def test_shortlist_migration(self):
  s=np.array([[3.,2.,2.9,0.],[2.,3.,2.9,0.]]);y=np.array([0,1]);p='2'*64;cs=(Candidate('a',0,p,np.array([2]),np.array([[2.],[2.]])),Candidate('b',0,p,np.array([0]),np.array([[.1],[0.]])),Candidate('c',1,p,np.array([1]),np.array([[0.],[.1]])),Candidate('d',1,p,np.array([2]),np.array([[0.],[0.]])));current={c.source:p for c in cs};a=choose(s,y,cs,current,quota=1);self.assertEqual(a['chosen'][0],'b');self.assertEqual(a,choose(s,y,cs,current,quota=1,mode='dense'))
