import unittest
from dataclasses import replace
from episode_lease import *
from run_wave5 import new_stream,emit,add_witness,evaluate
from chart_partition import evaluate_split
class TestLease(unittest.TestCase):
 def setUp(self):
  self.s,self.j=new_stream()
  self.a=emit(self.s,self.j,'relation',2,('a',('x',),'b'))
  self.b=emit(self.s,self.j,'relation',3,('c',('x',),'d'))
  self.q=emit(self.s,self.j,'query',4,(('raw',),None,()))
 def test_exact(self):self.assertEqual(len(self.j.authorize(self.q,(self.a,self.b)).observed_witnesses),2)
 def test_copy(self):
  with self.assertRaises(ValueError):self.j.authorize(self.q,(self.a,replace(self.b)))
 def test_duplicate(self):
  with self.assertRaises(ValueError):self.j.authorize(self.q,(self.a,self.a))
 def test_omit(self):
  with self.assertRaises(ValueError):self.j.authorize(self.q,(self.a,))
 def test_reverse(self):
  with self.assertRaises(ValueError):self.j.authorize(self.q,(self.b,self.a))
 def test_stale(self):
  emit(self.s,self.j,'begin',5,(None,))
  with self.assertRaises(ValueError):self.j.authorize(self.q,(self.a,self.b))
 def test_unaccepted_new_source_event_invalidates_query(self):
  self.s.observe('begin',5,(None,))
  with self.assertRaises(ValueError):self.j.authorize(self.q,(self.a,self.b))
 def test_gap_reject_without_mutation(self):
  s,j=new_stream();a=s.observe('relation',2,('a',('x',),'b'));b=s.observe('relation',3,('c',('x',),'d'))
  with self.assertRaises(ValueError):j.append(b)
  self.assertEqual(len(j.rows),1);j.append(a);j.append(b);self.assertEqual(len(j.rows),3)
 def test_duplicate_append_refuses(self):
  with self.assertRaises(ValueError):self.j.append(self.b)
 def test_foreign_append_refuses(self):
  s,j=new_stream();a=emit(s,j,'relation',2,('a',('x',),'b'))
  with self.assertRaises(ValueError):self.j.append(a)
 def test_monotonic_clock(self):
  with self.assertRaises(ValueError):self.s.observe('begin',1,(None,))
 def test_switch_new_lease(self):
  s,j=new_stream((0.,0.));a=emit(s,j,'relation',2,('a',('x',),'b'))
  emit(s,j,'switch',3,(('switch',),(1.,0.)));b=emit(s,j,'relation',4,('c',('x',),'d'));q=emit(s,j,'query',5,(('raw',),None,()))
  with self.assertRaises(ValueError):j.authorize(q,(a,b))
  self.assertEqual(j.authorize(q,(b,)).previous_sensor,(0.,0.))
 def test_actual_split_and_collision(self):
  o=evaluate_split(197);self.assertTrue(o['admitted'])
  self.assertGreater(o['results']['supported_context_True_local_chart_pooledFalse']['correct'],0)
  self.assertGreater(o['results']['unknown_collision_context_True_local_chart_pooledFalse']['unsupported_answer'],0)
if __name__=='__main__':unittest.main()
