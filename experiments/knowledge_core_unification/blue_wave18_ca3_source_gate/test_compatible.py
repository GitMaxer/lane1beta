import unittest
import numpy as np
from .gate import Witness
from .compatible import build_bank,select
from ..blue_wave17_hypergraph.native_candidate import hasharray
class TestCompatible(unittest.TestCase):
 def setUp(self):
  self.pin='a'*64;self.x=np.eye(64,dtype=np.float32)[:3];self.p=np.eye(3);self.w={i:Witness(i,hasharray(x),tuple(self.p[i]),(str(i),),self.pin,3)for i,x in enumerate(self.x)}
  self.bank=build_bank(self.w,[dict(index=i,selected_sha=hasharray(x),selected=x.tolist())for i,x in enumerate(self.x)],self.pin)
 def test_qualified(self):
  a=select(self.w,self.bank,0,hasharray(self.x[0]),self.p[1],self.pin,self.x[0]+self.x[1]);self.assertEqual(a.row,1);self.assertEqual(a.status,'compatible_observed_row')
 def test_deranged(self):
  for mode,i in [('derange1',2),('derange2',0)]:
   self.assertEqual(select(self.w,self.bank,0,hasharray(self.x[0]),self.p[1],self.pin,self.x[0]+self.x[1],mode=mode).row,i)
 def test_consistent_and_stale(self):
  self.assertEqual(select(self.w,self.bank,0,hasharray(self.x[0]),self.p[0],self.pin,self.x[0]).status,'consistent')
  self.assertEqual(select(self.w,self.bank,0,hasharray(self.x[0]),self.p[1],'b'*64,self.x[0]).status,'unqualified')
 def test_refusal(self):
  self.assertEqual(select(self.w,{0:self.bank[0]},0,hasharray(self.x[0]),self.p[1],self.pin,self.x[0]).status,'no_qualified_compatible_row')
  corrupt=dict(self.bank);corrupt[1]=tuple(self.x[0]);self.assertRaises(ValueError,select,self.w,corrupt,0,hasharray(self.x[0]),self.p[1],self.pin,self.x[0])
if __name__=='__main__':unittest.main()
