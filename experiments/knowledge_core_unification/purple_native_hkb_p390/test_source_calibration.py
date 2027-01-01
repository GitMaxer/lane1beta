"""Actual HKB source-only calibration, synthetic source code fixtures."""
import unittest
from dataclasses import replace
from .hkb_palette import PaletteMemory,ACQUIRE,REVISE
from .source_calibration import fit,read as read_pinned
def read(memory,theta,subject,context,**kw):return read_pinned(memory,theta,subject,context,expected_theta_sha=theta.fingerprint,**kw)

FIX=(('quartz','visible','quartz lamp'),('obsidian','visible','obsidian lamp'))
V={'quartz lamp':(1.,)+(0.,)*63,'obsidian lamp':(0.,1.)+(0.,)*62}
def v(s):return V[s]
def initial(w=256):
 m=PaletteMemory.initial(w);return m,fit(m,FIX,v)
class TestCalibration(unittest.TestCase):
 def test_mapping_source_only_and_order(self):
  for w in (256,512):
   m,t=initial(w)
   self.assertEqual(t,fit(m,reversed(FIX),v))
   self.assertEqual(dict(t.prototypes),{'high':V['quartz lamp'],'low':V['obsidian lamp']})
   self.assertEqual({e.source_phrase:e.value for e in t.exemplars},{'quartz lamp':'high','obsidian lamp':'low'})
 def test_unrelated_page_generation_and_revision(self):
  for w in (256,512):
   m,t=initial(w);old=m.read('quartz','visible');h=t.fingerprint
   self.assertEqual(read(m,t,'amber','visible').status,'target_source_not_authorized')
   m.writes(ACQUIRE)
   self.assertNotEqual(old['generation'],m.read('quartz','visible')['generation'])
   self.assertEqual(old['proof'],m.read('quartz','visible')['proof'])
   self.assertEqual(read(m,t,'amber','visible').vector,V['quartz lamp'])
   self.assertEqual(read(m,t,'amber','infrared').vector,V['obsidian lamp'])
   m.writes(REVISE);self.assertEqual(read(m,t,'amber','visible').vector,V['obsidian lamp'])
   m.revoke_one('jade','visible');self.assertEqual(read(m,t,'jade','visible').status,'target_source_not_authorized')
   m.conflict('onyx','visible',8);self.assertEqual(read(m,t,'onyx','visible').status,'target_source_not_authorized')
   self.assertEqual(read(m,t,'amber','infrared').theta_sha,h)
 def test_calibration_source_revision_local(self):
  m,t=initial();m.writes(ACQUIRE);m.writes((('quartz','visible',8,1),))
  self.assertEqual(read(m,t,'amber','visible').status,'calibration_source_stale')
  self.assertEqual(read(m,t,'jade','visible').vector,V['obsidian lamp'])
  self.assertFalse(read(m,t,'jade','visible').execution_permitted)
 def test_calibration_source_revoke_local(self):
  m,t=initial();m.writes(ACQUIRE);m.revoke_one('obsidian','visible')
  self.assertEqual(read(m,t,'jade','visible').status,'calibration_source_stale')
  self.assertEqual(read(m,t,'amber','visible').vector,V['quartz lamp'])
 def test_calibration_source_conflict_local(self):
  m,t=initial();m.writes(ACQUIRE);m.conflict('quartz','visible',8)
  self.assertEqual(read(m,t,'amber','visible').status,'calibration_source_stale')
  self.assertEqual(read(m,t,'jade','visible').vector,V['obsidian lamp'])
 def test_observed_value_swap_refit_not_hardcoded(self):
  m,t=initial();m.writes((('quartz','visible',8,1),('obsidian','visible',56,1)));m.writes(ACQUIRE)
  self.assertEqual(read(m,t,'amber','visible').status,'calibration_source_stale')
  self.assertEqual(read(m,t,'jade','visible').status,'calibration_source_stale')
  n=fit(m,FIX,v);self.assertNotEqual(n.fingerprint,t.fingerprint)
  self.assertEqual(dict(n.prototypes),{'low':V['quartz lamp'],'high':V['obsidian lamp']})
  self.assertEqual(read(m,n,'amber','visible').vector,V['obsidian lamp'])
 def test_unknown_and_uncertain(self):
  m,t=initial();m.writes(ACQUIRE)
  for subject,context,u in [('amber','uv',False),('amber','visible',True)]:
   r=read(m,t,subject,context,uncertain=u);self.assertEqual(r.status,'target_source_not_authorized');self.assertIsNone(r.vector);self.assertFalse(r.execution_permitted)
 def test_invalid_fixtures(self):
  m,t=initial()
  for fixtures,vec in [(FIX+FIX,v),(FIX,lambda p:[0.]*64),(FIX,lambda p:[1.]*63),(FIX,lambda p:[float('nan')]*64)]:
   with self.assertRaises(ValueError):fit(m,fixtures,vec)
 def test_wrong_width(self):
  m,t=initial(256)
  with self.assertRaises(ValueError):read(PaletteMemory.initial(512),t,'quartz','visible')
 def test_frozen_operator_pin_and_structural_binding(self):
  m,t=initial();h=t.fingerprint;m.writes(ACQUIRE)
  changed=replace(t,prototypes=tuple((c,V['obsidian lamp'] if c=='high' else p)for c,p in t.prototypes))
  with self.assertRaises(ValueError):read_pinned(m,changed,'amber','visible',expected_theta_sha=h)
  with self.assertRaises(ValueError):read_pinned(m,changed,'amber','visible',expected_theta_sha=changed.fingerprint)
  self.assertEqual(read_pinned(m,t,'amber','visible',expected_theta_sha=h).vector,V['quartz lamp'])
