import unittest
import numpy as np
from experiments.knowledge_core_unification.yellow.y483.adapter import stat
from experiments.knowledge_core_unification.yellow.y485.online import pack
from experiments.knowledge_core_unification.yellow.y537.compute_prior import feature,Model,begin,predict,observe
def fixture():
 a=np.zeros((1,128),dtype='f4');s=stat(a)
 p=dict(pyr={k:s for k in ('v_s','v_d','v_a','refr','ca','energy','ado_i','allo','noise')},dendrite={k:s for k in ('branch_v','plateau')},refr_eligible=1.)
 pre=dict(clock=[0,0],phase='awake',chem=[[.9,.1,0.,.1]]*2,phys=[p,p],pyr_raw=[{k:pack(a) for k in ('v_s','v_d','refr')}]*2,mesh=s,input=s,history=[[False,False]]*8)
 g=[dict(pending=True,mass=.25,count=2,remaining=1,cursor=0,qmax=.15)]*2
 return pre,g
class Test(unittest.TestCase):
 def setUp(self):
  self.p,self.g=fixture();n=len(feature(self.p,self.g,'phys'));self.m=Model('phys',(0.,)*n,(1.,)*n,(0.,)*(n+1),.85,.25)
 def test_causal(self):
  s=begin();d=predict(self.m,s,self.p,self.g,True,'adaptive');self.assertTrue(d['attempt']);self.assertFalse(d['physical_authority']);s,u=observe(self.m,s,d,True);self.assertGreater(s['bias'],0);self.assertTrue(u['updated'])
  d=predict(self.m,s,self.p,self.g,True,'adaptive');self.assertFalse(d['attempt'])
  with self.assertRaises(ValueError):observe(self.m,s,d,True)
  z,u=observe(self.m,s,d,None);self.assertEqual(z['bias'],s['bias']);self.assertFalse(u['updated'])
 def test_fallback(self):
  s=begin();arr=[]
  for i in range(13):
   d=predict(None,s,self.p,self.g,True,'periodic');arr.append(d['attempt']);s,_=observe(None,s,d,False if d['attempt'] else None)
  self.assertEqual([i for i,x in enumerate(arr) if x],[0,4,8,12])
 def test_unknown_not_negative(self):
  s=begin();d=predict(self.m,s,self.p,self.g,False,'adaptive');self.assertFalse(d['attempt']);s,u=observe(self.m,s,d,None);self.assertEqual(s['observed'],0);self.assertEqual(s['bias'],0)
 def test_missing_earned_label(self):
  s=begin();d=predict(self.m,s,self.p,self.g,True,'adaptive')
  with self.assertRaises(ValueError):observe(self.m,s,d,None)
if __name__=='__main__':unittest.main()
