import unittest
import numpy as np
from sll_collapse_audit import margin, METAL, WOOD, cohort, summarize_writers
class TestSLL(unittest.TestCase):
 def test_signed(self):
  s=np.zeros(50257,dtype=np.float32);s[METAL]=2.25;s[WOOD]=3.5
  self.assertEqual(margin(s,METAL),(-1.25,-1.25));self.assertEqual(margin(s,WOOD),(-1.25,1.25));self.assertEqual(margin(s,None),(-1.25,None))
 def test_eventless_not_decision(self):
  r=dict(eventful=False,winner=None,target_id=METAL,margin=9.,signed=9.,exact=False)
  z=cohort([r]);self.assertEqual((z['n'],z['eventful'],z['metal_preferred'],z['first_correct']),(1,0,0,0));self.assertIsNone(z['requested_signed_margin']['median'])
 def test_writer_dose(self):
  r=dict(scored=True,ticks=[1,2,3,4],w_applied=.3,actual_applied_norm=.2,temporal_applied=.1,mesh_applied=.5)
  z=summarize_writers([r,dict(r,scored=False,w_applied=0.)]);self.assertEqual((z['n'],z['scored'],z['eventless'],z['ticks']),(2,1,1,8));self.assertEqual(z['dose']['w_applied']['sum'],.3)
if __name__=='__main__':unittest.main()
