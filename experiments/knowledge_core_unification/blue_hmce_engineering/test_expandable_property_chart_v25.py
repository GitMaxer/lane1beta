import unittest,dataclasses
import numpy as np
from expandable_property_chart_v25 import *
from run_expandable_property_chart_v25 import panel,registry,run
class T(unittest.TestCase):
 def test_dynamic_stable_and_ambiguous(self):
  d=run();w=d['windows'];self.assertEqual(w[0]['source_admission']['details']['kind']['slots'],[]);self.assertEqual(w[2]['source_admission']['details']['kind']['slots'],['metal','wood']);self.assertEqual(w[3]['source_admission']['details']['kind']['active_A_to_B'],['metal','stone','wood']);self.assertNotIn('cloth',w[5]['source_admission']['details']['kind']['active_A_to_B']);self.assertIn('cloth',w[5]['source_admission']['details']['kind']['active_B_to_A']);self.assertTrue(d['old_descriptor_parity']);self.assertGreater(w[-1]['capacity']['local_internal_reserved_dim'],64)
 def test_atomic_rejects_bad_sources(self):
  reg=registry();c=ExpandableChart(reg);train,held=panel(reg,0);base=c.snapshot()['sha256']
  for rows in (train+held,train+(train[0],),(dataclasses.replace(train[0],revision=False),*train[1:]),(dataclasses.replace(train[0],source_id='forged'),*train[1:])):
   with self.assertRaises((ValueError,RuntimeError)):c.observe(rows,0)
   self.assertEqual(c.snapshot()['sha256'],base)
 def test_cal_only_label_not_allocate(self):
  reg=registry();c=ExpandableChart(reg);train,_=panel(reg,0);c.observe(train,0);train,_=panel(reg,1);rows=[]
  for s in train:
   if s.split=='cal'and b'tags metal 'in s.raw:
    raw=s.raw.replace(b'tags metal ',b'tags alien ');s=dataclasses.replace(s,raw=raw,source_id='v25-'+sha(raw)[:32]);
   rows.append(s)
  c.observe(rows,1);self.assertNotIn('alien',c._slots['kind']);self.assertNotIn('metal',c._slots['kind'])
 def test_capacity_atomic(self):
  reg=registry();c=ExpandableChart(reg,Config(max_labels=2));
  for w in range(3):c.observe(panel(reg,w)[0],w)
  old=c.snapshot()['sha256']
  with self.assertRaises((ValueError,RuntimeError)):c.observe(panel(reg,3)[0],3)
  self.assertEqual(old,c.snapshot()['sha256'])
 def test_held_no_state_change(self):
  reg=registry();c=ExpandableChart(reg);train,held=panel(reg,0);c.observe(train,0);q=np.ones(64,dtype=np.float32);b=c.snapshot()['sha256'];d=c.diagnostic(held,q);self.assertEqual(d['native_vector_sha'],sha(q.tobytes()));self.assertEqual(c.snapshot()['sha256'],b)
  with self.assertRaises((ValueError,RuntimeError)):c.diagnostic(train,q)
if __name__=='__main__':unittest.main()
