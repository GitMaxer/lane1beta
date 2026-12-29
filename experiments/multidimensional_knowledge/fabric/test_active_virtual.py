import unittest
from active_virtual import *
class Tests(unittest.TestCase):
 def test_rank_sweep(self):
  a,o,r,v,t=init(SEEDS[0]);p=Plant(SEEDS[0]);x,y,h=acquire(a,o,r,'rank',lambda x:p.observe(x,2))
  m=Candidate(np.array(x[:181]),np.array(y[:181]),np.array(v),np.array([p.observe(z,2)for z in v]),list(range(A)),0)
  self.assertEqual(m.rank,181)
 def test_split(self):
  a,o,r,v,t=init(SEEDS[0]);p=Plant(SEEDS[0])
  for mode in ('random','rank','adaptive'):
   x,y,h=acquire(a,o,r,mode,lambda x:p.observe(x,0))
   self.assertEqual(len(set(x)),256);self.assertFalse(set(x)&(set(v)|set(t)))
 def test_path_blind(self):
  a,o,r,v,t=init(SEEDS[0]);p=Plant(SEEDS[0]);hidden=set(v)|set(t)
  def modified(x):
   if x in hidden:return (99,98)
   return p.observe(x,0)
  self.assertEqual(acquire(a,o,r,'adaptive',lambda x:p.observe(x,0)),acquire(a,o,r,'adaptive',modified))
 def test_constant(self):
  a,o,r,v,t=init(SEEDS[0]);p=Plant(SEEDS[0]);x,y,h=acquire(a,o,r,'adaptive',lambda x:p.observe(x,4))
  m=Candidate(np.array(x[:64]),np.array(y[:64]),np.array(v),np.array([p.observe(z,4)for z in v]),[],32)
  self.assertEqual(m.rank,1)
  self.assertTrue(np.all(m.predict(np.array(t))==p.observe(t[0],4)[0]))
 def test_conflict(self):
  a,o,r,v,t=init(SEEDS[0]);p=Plant(SEEDS[0]);x,y,h=acquire(a,o,r,'adaptive',lambda x:p.observe(x,5))
  m=Candidate(np.array(x[:64]),np.array(y[:64]),np.array(v),np.array([p.observe(z,5)for z in v]),h[63],32)
  self.assertTrue(np.all(m.predict(np.array(t))<0))
if __name__=='__main__':unittest.main()
