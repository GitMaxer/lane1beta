import unittest
from dataclasses import replace
from types import SimpleNamespace
from .view import classify,ConsensusSample
from .delta import update
from ..purple_hkb_fast_tape_jan01.tape import Chain,leaf

class Tests(unittest.TestCase):
 def fixtures(self):
  a=Chain('a',('a0','a1','a2'),(1,2,3,1,1,0),'fit',(None,.5,None,None),('g0','g1'),b'a'*32);b=Chain('b',('b0','b1','b2'),a.cell,'fit',a.alphas,('g2','g3'),b'b'*32)
  e={k:SimpleNamespace(row=SimpleNamespace(left=k+'left',right=k+'right'))for k in a.events+b.events};return a,b,e
 def test_exact_agreement_is_one_sample_only_full_provenance(self):
  a,b,e=self.fixtures();z,r=classify((a,b),1,e,'strict');self.assertIsNone(z);self.assertEqual(r[0],'duplicate_agree')
  z,r=classify((a,b),1,e,'exact_consensus');self.assertIs(type(z),ConsensusSample);self.assertEqual(z.events,tuple(sorted(a.events+b.events)));self.assertEqual(z.alphas[1],a.alphas[1]);self.assertEqual(r[0],'duplicate_agree_consensus');self.assertEqual(leaf(z,1).sem,leaf(a,1).sem);self.assertNotEqual(leaf(z,1).prov,leaf(a,1).prov)
 def test_no_approximate_or_leaked_agreement(self):
  a,b,e=self.fixtures();v=replace(b,alphas=(None,.500000000000001,None,None));self.assertEqual(classify((a,v),1,e,'exact_consensus')[1][0],'duplicate_conflict')
  v=replace(b,part='validate');self.assertEqual(classify((a,v),1,e,'exact_consensus')[1][0],'cross_partition_duplicate')
  v=replace(b,groups=a.groups);z,r=classify((a,v),1,e,'exact_consensus');self.assertIsNone(z);self.assertEqual(r[0],'duplicate_agree')
  e[b.events[0]].row.left=e[a.events[0]].row.left;z,r=classify((a,b),1,e,'exact_consensus');self.assertIsNone(z)
 def test_wrong_transition_refused(self):self.assertRaises(ValueError,update,None,None)
if __name__=='__main__':unittest.main()
