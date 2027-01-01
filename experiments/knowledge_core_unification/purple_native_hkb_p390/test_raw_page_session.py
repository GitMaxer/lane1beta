"""Detached raw page sharing exact stock frames/receipts and stale/corrupt refusal."""
import unittest
from unittest.mock import patch
from .raw_page_session import RawAddressSession,compose_many_raw
from . import composed_palette as cp
from .composition_batch import compose_many
from .composed_detached import QUERIES,V
from .source_calibration import fit
class TestRawPage(unittest.TestCase):
 def initial(self,w=256):
  m=cp.ComposedMemory.initial(w);m.aliases(cp.ALIAS_ACQUIRE);return m,fit(m,cp.FIXTURES,V.__getitem__)
 def test_exact_read_frames(self):
  for w in (256,512):
   m,t=self.initial(w);s=RawAddressSession(m.interface)
   for ss,c,p in [('cobalt','visible',cp.ALIAS),('silver','visible',cp.ALIAS),('amber','visible',cp.PRED),('jade','visible',cp.PRED),('cobalt','uv',cp.ALIAS),('teal','visible',cp.ALIAS)]:
    q=cp.packet(ss,c,p);self.assertEqual(s.read(q),m.interface.read(q))
   self.assertTrue(s.finalize());self.assertEqual(s.metrics()['full_issued_validations'],2);self.assertFalse(s.cache)
 def test_exact_composition_lifecycle(self):
  for w in (256,512):
   m,t=self.initial(w)
   for phase in ('acquire','revise','revoke','conflict'):
    if phase=='revise':m.aliases(cp.ALIAS_REVISE)
    elif phase=='revoke':m.revoke_alias('violet','visible')
    elif phase=='conflict':m.conflict_alias('cobalt','visible','amber')
    a=compose_many(m,t,t.fingerprint,QUERIES);b=compose_many_raw(m,t,t.fingerprint,QUERIES)
    self.assertEqual(a['receipts'],b['receipts']);self.assertEqual(b['status'],'complete_current')
    self.assertGreater(b['metrics']['address_live_facts'],b['metrics']['page_decodes'])
    self.assertEqual(b['metrics']['full_issued_validations'],2)
 def test_stale_after_legitimate_source_update(self):
  m,t=self.initial();s=RawAddressSession(m.interface);m.aliases(cp.ALIAS_REVISE)
  with self.assertRaises(ValueError):s.read(cp.packet('cobalt','visible',cp.ALIAS))
  self.assertFalse(s.finalize());self.assertFalse(s.cache)
 def test_corrupt_page_preflight(self):
  m,t=self.initial();p=m.interface.gate.issued.memory.blocks[0];original=p.signal
  object.__setattr__(p,'signal',bytes([original[0]^1])+original[1:])
  b=compose_many_raw(m,t,t.fingerprint,QUERIES);self.assertEqual(b['status'],'raw_page_preflight_refusal');self.assertEqual(b['receipts'],())
 def test_corrupt_unused_page_mid_batch(self):
  m,t=self.initial();p=m.interface.gate.issued.memory.blocks[-1];orig=p.signal;origread=RawAddressSession.read;changed=False
  def mutate(s,q):
   nonlocal changed
   r=origread(s,q)
   if not changed:changed=True;object.__setattr__(p,'signal',bytes([orig[0]^1])+orig[1:])
   return r
  with patch.object(RawAddressSession,'read',mutate):
   b=compose_many_raw(m,t,t.fingerprint,QUERIES);self.assertEqual(b['receipts'],());self.assertNotEqual(b['status'],'complete_current')
 def test_corrupt_slot_detected(self):
  m,t=self.initial();s=RawAddressSession(m.interface);slot=s.pages[0].slots[0];object.__setattr__(slot,'proof','0'*64)
  status,_=s.recover(slot.key);self.assertEqual(status,'interference');self.assertFalse(s.finalize())
 def test_exact_strong_flat_same_session(self):
  m,t=self.initial()
  a=compose_many(m,t,t.fingerprint,QUERIES,flat_fields=True,graph_strategy='flat')
  b=compose_many_raw(m,t,t.fingerprint,QUERIES,flat_fields=True,graph_strategy='flat')
  self.assertEqual(a['receipts'],b['receipts'])
  self.assertEqual(b['metrics']['page_decodes'],0)
  self.assertEqual(b['metrics']['full_issued_validations'],2)
