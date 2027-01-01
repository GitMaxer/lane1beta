"""Deterministic stopping gate contract; no native evidence claimed."""
import unittest,copy
from .fit_stop import fit_gate,stop_at
def row():
 return dict(free_correct=True,free_ids=[99],target=[99],free_eos=True,free_physical_ticks=4,teacher=dict(candidate_count=50257,event=True,top1=True,eos=True,physical_ticks=4))
class TestFitStop(unittest.TestCase):
 def test_gate_requires_fit4_and_physical_eos(self):
  self.assertTrue(fit_gate([row()for _ in range(4)]));self.assertFalse(fit_gate([row()]*3))
  for k,v in [('event',False),('top1',False),('eos',False),('candidate_count',2),('physical_ticks',0)]:
   rows=[row()for _ in range(4)];rows[0]['teacher'][k]=v;self.assertFalse(fit_gate(rows))
  rows=[row()for _ in range(4)];rows[0]['free_eos']=False;self.assertFalse(fit_gate(rows))
 def test_earliest_consecutive(self):
  self.assertEqual(stop_at([(8,True),(12,True),(16,False)]),12)
  self.assertEqual(stop_at([(8,True),(12,False),(16,True),(20,True)]),20)
  self.assertEqual(stop_at([(8,False),(12,True),(16,False)]),32)
  with self.assertRaises(ValueError):stop_at([(9,True)])
