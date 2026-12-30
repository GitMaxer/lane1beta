import unittest
import numpy as np
from scoped_chart_bridge import inventory,affected
from chart_bridge import Measurement,Measurements
from occurrence_atlas import OccurrenceSchema,Slot,OccurrenceCoreAdapter,AnchorStore
from semantic_atlas import RoleBinding
from knowledge_core import KnowledgeCore
from experiment_core import row
class Tests(unittest.TestCase):
 def test_exact_membership(self):
  m=Measurements();r=Measurement(0,0,0,.0,'e0','g0','fit');m.add(r);a,_=inventory(m,{0},2,2);m.add(Measurement(0,0,0,-0.,'e1','g1','fit'));b,_=inventory(m,{0},2,2);self.assertNotEqual(a,b);self.assertEqual(affected(a[0],b[0],('local','shared')),frozenset({0}));self.assertEqual(affected(a[0],b[0],('shared','shared')),frozenset({0,1}));m.revoke('e1');self.assertEqual(inventory(m,{0},2,2)[0],a)
  m.add(Measurement(0,0,1,1.,'e2',1,'fit'))
  with self.assertRaises(ValueError):inventory(m,{0},2,2)
 def test_occurrence_and_forged_store(self):
  s=OccurrenceSchema((('agent','a0'),('patient','p0'),('patient','p1')));k=KnowledgeCore(roles=s.pair_schema.roles);v=np.eye(64)[:3]
  for name,z in zip(('a','b','c'),v):k.add_anchor(name,z)
  store=AnchorStore('w',{x:k.anchors.code(x)for x in ('a','b','c')});reg=dict(zip(k.roles,s.slots));a=OccurrenceCoreAdapter(k,'w',store,s,reg);raw=[];row(k,'w','e',('a','b','b'),raw);b,proof=a.binding('e');self.assertEqual(b.anchors,('a','b','b'));self.assertEqual(len(proof),2);self.assertEqual(s.pair_schema.encode(store,b)[2],40)
  self.assertEqual(s.bind('e','w',(Slot('patient','p1','b'),Slot('agent','a0','a'),Slot('patient','p0','b'))),b)
  with self.assertRaises(ValueError):RoleBinding('e','w',s.pair_schema.roles,b.anchors)
  with self.assertRaises(ValueError):s.bind('e','w',(Slot('agent','a0','a'),Slot('patient','p0','b'),Slot('patient','p0','c')))
  forged=AnchorStore('w',{'a':v[1],'b':v[1],'c':v[2]})
  with self.assertRaises(ValueError):OccurrenceCoreAdapter(k,'w',forged,s,reg)
 def test_variable_shape_refusal(self):
  s=OccurrenceSchema((('a','0'),('b','1')))
  with self.assertRaises(ValueError):s.bind('e','w',(Slot('a','0','x'),))
  with self.assertRaises(ValueError):OccurrenceSchema((('a','0'),('b','0')))
if __name__=='__main__':unittest.main()
