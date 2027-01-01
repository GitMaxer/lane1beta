"""Immediate pre-threshold projection and no invented event history."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack
from .carrier import immediate
class Immediate(unittest.TestCase):
 def case(self):
  raw=dict(v_s=pack(np.array([-45.,-30.,-70.,-55.]+[-65.]*124,dtype='f4')),refr=pack(np.array([0.,1.,0.,0.]+[1.]*124,dtype='f4')))
  return dict(chem=[[.9,.1,.2,.1]]*2,phase='awake',pyr_raw=[raw,raw],phys=[dict(refr_eligible=3/128)]*2,history=[])
 def test_eligible_threshold(self):
  self.assertEqual(immediate(self.case(),0),dict(threshold=-45.,safe=True))
 def test_chemistry_gate(self):
  x=self.case();x['chem'][0]=[.2,.1,.2,.1];self.assertFalse(immediate(x,0)['safe'])
 def test_sleep_refusal(self):
  x=self.case();x['phase']='nrem';self.assertFalse(immediate(x,1)['safe'])
 def test_no_eligible(self):
  x=self.case();x['pyr_raw'][0]['refr']=pack(np.ones(128,dtype='f4'));x['phys'][0]=dict(refr_eligible=0.);self.assertEqual(immediate(x,0)['threshold'],-120.)
 def test_partial_history_not_used(self):
  x=self.case();a=immediate(x,0);x['history']=[[True,False]]*7;self.assertEqual(immediate(x,0),a)
 def test_eligibility_corruption(self):
  x=self.case();x['phys'][0]=dict(refr_eligible=1.)
  with self.assertRaises(AssertionError):immediate(x,0)
