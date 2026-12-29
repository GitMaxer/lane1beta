import unittest
from sensor_algebra import *
class Tests(unittest.TestCase):
 def test_candidate_consensus(self):
  q=X[:,0].copy()
  self.assertEqual(compose(q,[(1,),tuple(range(5)),tuple(range(3))],[False,True,True]),1)
  self.assertEqual(compose(q,[tuple(range(4)),(1,),(1,)],[True,False,False]),-1)
  self.assertEqual(compose(q,[(),(1,),(1,)],[False]*3),-1)
 def test_unknown_oracle(self):
  y,fit,val,test=world(SEEDS[0])
  self.assertIsNone(target(y,int(test[0]),('novel',0),0))
  self.assertIsNotNone(target(y,int(test[0]),('novel',1),0))
  self.assertIsNone(target(y,int(test[0]),('known',-1),6))
 def test_novel_stage_disjoint(self):
  s=Sensor(SEEDS[0],'additive')
  for a in range(3):
   self.assertFalse(any(np.array_equal(i,j) for i in s.unknown['fit'][a] for j in s.unknown['test'][a]))
 def test_dataset_shapes(self):
  s=Sensor(SEEDS[0],'additive'); x,i,c,t=dataset(s,[1,2],'test',2)
  self.assertEqual(x.shape,(28,2,64)); self.assertEqual(t.shape,(28,3))
if __name__=='__main__':unittest.main()
