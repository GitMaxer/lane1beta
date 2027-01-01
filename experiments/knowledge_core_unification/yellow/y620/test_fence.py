import unittest,copy
from experiments.knowledge_core_unification.yellow.y620.live_fence import LiveFence
class Fence(unittest.TestCase):
 def setUp(self):
  self.p=dict(owner='a',rng='b',clock=[3,3],weight='c',source_pin='d',h_sha='e',h_payload_sha='f',source_owner='x',generation='g',epoch=2,address_sha='z',receipt_sha='r',receipt_source='d',receipt_field='e',receipt_generation='g',receipt_plan='p',receipt_status='qualified_online_support',receipt_values_sha='v');self.f={k:self.p[k] for k in ('owner','rng','clock','weight','source_pin','h_sha')}
 def test_exact_and_expiry(self):
  x=LiveFence(self.p,self.f);self.assertTrue(x.verify_pins(self.p));x.close()
  with self.assertRaises(ValueError):x.verify_pins(self.p)
 def test_current_reversible_mismatch(self):
  x=LiveFence(self.p,self.f)
  for k,v in [('rng','changed'),('owner','changed'),('clock',[4,4]),('weight','changed'),('generation','stale'),('receipt_sha','archive'),('receipt_values_sha','changed')]:
   p=copy.deepcopy(self.p);p[k]=v
   with self.assertRaises(ValueError):x.verify_pins(p)
  self.assertTrue(x.verify_pins(self.p))
 def test_foreign_physical_root(self):
  with self.assertRaises(ValueError):LiveFence(self.p,{**self.f,'owner':'foreign'})
 def test_caller_clock_list_mutation_cannot_move_fence(self):
  x=LiveFence(self.p,self.f);self.p['clock'][0]+=1
  with self.assertRaises(ValueError):x.verify_pins(self.p)
 def test_refused_or_missing_measurement(self):
  for change in ({'receipt_status':'refused'},{'receipt_values_sha':None}):
   with self.assertRaises(ValueError):LiveFence({**self.p,**change},self.f)
if __name__=='__main__':unittest.main()
