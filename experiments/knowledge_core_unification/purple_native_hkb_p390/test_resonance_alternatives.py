"""Actual HKB source roster, no mean or silent competitor omission."""
import unittest
from dataclasses import replace
from .hkb_palette import PaletteMemory,ACQUIRE,REVISE
from . import resonance_alternatives as a
from .source_calibration import fit as single_fit,read as single_read
FIX=(('quartz','visible','quartz lamp'),('onyx','visible','onyx lamp'),('obsidian','visible','obsidian lamp'))
V={'quartz lamp':(1.,)+(0.,)*63,'onyx lamp':(0.,1.)+(0.,)*62,'obsidian lamp':(0.,0.,1.)+(0.,)*61}
def initial(width=256):
 m=PaletteMemory.initial(width);m.writes(ACQUIRE);return m,a.fit(m,FIX,V.__getitem__)
def read(m,t,s,c,**kw):return a.read(m,t,s,c,expected_theta_sha=t.fingerprint,**kw)
class TestAlternatives(unittest.TestCase):
 def test_both_widths_full_roster_flat_and_single(self):
  for w in (256,512):
   m,t=initial(w);self.assertEqual(t,a.fit(m,reversed(FIX),V.__getitem__))
   for flat in (False,True):
    r=read(m,t,'amber','visible',flat=flat);self.assertEqual(r['status'],'separate_current_resonances');self.assertEqual(len(r['alternatives']),2)
    self.assertEqual({x['vector']for x in r['alternatives']},{V['quartz lamp'],V['onyx lamp']})
    self.assertEqual(len(r['roster']),3);self.assertEqual(len(r['current_competitors']),2);self.assertIsNone(r['selected']);self.assertIsNone(r['selected_vector'])
    self.assertFalse(r['execution_permitted']);self.assertFalse(r['source_authority'])
    other=read(m,t,'amber','infrared',flat=flat);self.assertEqual(other['status'],'unique_current_resonance');self.assertEqual(other['selected_vector'],V['obsidian lamp'])
   single=single_fit(m,(FIX[0],FIX[2]),V.__getitem__)
   r=single_read(m,single,'amber','visible',expected_theta_sha=single.fingerprint)
   self.assertEqual(r.vector,V['quartz lamp']) # narrower explicit roster, not equal roster
 def test_target_local_revision_no_roster_change(self):
  m,t=initial();old=read(m,t,'amber','visible');m.writes(REVISE)
  new=read(m,t,'amber','visible');self.assertNotEqual(old['generation'],new['generation']);self.assertEqual(new['theta_sha'],old['theta_sha']);self.assertEqual(new['status'],'unique_current_resonance');self.assertEqual(new['selected_vector'],V['obsidian lamp'])
  self.assertTrue(all(x['current_stable']for x in new['roster']))
 def test_class_move_keeps_old_competitors_and_exposes_new(self):
  m,t=initial();m.writes((('onyx','visible',8,1),))
  high=read(m,t,'amber','visible');low=read(m,t,'amber','infrared')
  self.assertEqual(high['status'],'calibration_roster_changed');self.assertEqual(len(high['alternatives']),2);self.assertEqual(len(high['current_competitors']),1);self.assertIsNone(high['selected'])
  self.assertEqual(low['status'],'calibration_roster_changed');self.assertEqual(len(low['alternatives']),1);self.assertEqual(len(low['current_competitors']),2);self.assertIsNone(low['selected'])
 def test_same_class_revision_stale_candidate_not_removed(self):
  m,t=initial();m.writes((('onyx','visible',56,1),))
  r=read(m,t,'amber','visible');self.assertEqual(r['status'],'calibration_source_stale');self.assertEqual(len(r['alternatives']),2);self.assertEqual(len(r['current_competitors']),2);self.assertIsNone(r['selected'])
  self.assertEqual(read(m,t,'amber','infrared')['status'],'unique_current_resonance')
 def test_conflict_or_weak_roster_abstains_conservatively(self):
  for operation in (lambda m:m.conflict('onyx','visible',8),lambda m:m.revoke_one('onyx','visible')):
   m,t=initial();operation(m)
   for c in ('visible','infrared'):
    r=read(m,t,'amber',c);self.assertEqual(r['status'],'calibration_roster_unresolved');self.assertEqual(len(r['unresolved_roster']),1);self.assertIsNone(r['selected']);self.assertEqual(len(r['roster']),3)
 def test_unknown_uncertain_target(self):
  m,t=initial()
  self.assertEqual(read(m,t,'amber','uv')['status'],'target_source_not_authorized')
  self.assertEqual(read(m,t,'amber','visible',uncertain=True)['status'],'target_source_not_authorized')
 def test_foreign_owner_and_pin(self):
  m,t=initial();foreign,_=initial()
  with self.assertRaises(ValueError):read(foreign,t,'amber','visible')
  with self.assertRaises(ValueError):a.read(m,t,'amber','visible',expected_theta_sha='0'*64)
  changed=replace(t,exemplars=t.exemplars[:-1])
  with self.assertRaises(ValueError):a.read(m,changed,'amber','visible',expected_theta_sha=t.fingerprint)
 def test_no_silent_fit_omission(self):
  m,t=initial();m.revoke_one('onyx','visible')
  with self.assertRaises(ValueError):a.fit(m,FIX,V.__getitem__)
