import unittest
import numpy as np
import identity_source_panel as p
from tagged_native_map import CurrentFactor,selected,MODES
class TaggedNativeMapTests(unittest.TestCase):
 def test_homonyms_aliases_current_and_facet(self):
  # Same identity, distinct literal aliases and participant orientation; same source facet.
  a=p.source_event('a','train','A',0,0,1,'sender');b=p.source_event('b','train','A',0,0,1,'recipient');c=p.source_event('c','heldout','A',2,2,0,'recipient');d=p.source_event('d','train','B',1,1,0,'recipient')
  for mode in MODES:
   fs=[CurrentFactor(s,mode,516)for s in (a,b,c,d)]
   try:
    q=[x.mask()for x in fs];self.assertTrue(all(x.current()for x in fs))
    if mode=='stock':self.assertTrue(all(x is None for x in q));continue
    for x in q:self.assertTrue(np.all((x==1)|(x==-1)))
    self.assertFalse(np.array_equal(q[0],q[3]))
    if mode=='opaque':self.assertTrue(np.array_equal(q[0],q[2]));self.assertFalse(np.array_equal(q[0],q[1]));self.assertNotEqual(fs[0].details['source_pin'],fs[2].details['source_pin'])
    if mode=='literal':self.assertTrue(np.array_equal(q[0],q[1]));self.assertFalse(np.array_equal(q[0],q[2]))
    if mode=='facet':self.assertTrue(np.array_equal(q[0],q[1]));self.assertTrue(np.array_equal(q[0],q[2]))
    x=np.arange(516,dtype=np.float32);np.testing.assert_array_equal(x*q[0]*q[0],x)
   finally:
    for f in fs:f.close();self.assertFalse(f.current())
 def test_invalid_claim_passthrough(self):
  for s in p.negatives():
   self.assertIsNone(selected(s));f=CurrentFactor(s,'opaque',516)
   try:self.assertIsNone(f.mask());self.assertFalse(f.details['qualified']);self.assertFalse(f.details['applied'])
   finally:f.close()
if __name__=='__main__':unittest.main()
