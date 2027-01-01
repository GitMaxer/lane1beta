"""Actual HKB 256/512 source proof+geometry composition, synthetic observations."""
import unittest
from unittest.mock import patch
from . import composed_palette as cp
from .source_calibration import fit
V={'quartz lamp':(1.,)+(0.,)*63,'obsidian lamp':(0.,1.)+(0.,)*62}
def v(s):return V[s]
def initial(w=256):
 m=cp.ComposedMemory.initial(w);return m,fit(m,cp.FIXTURES,v)
def read(m,t,s,c,h,**kw):return cp.compose(m,t,t.fingerprint,s,c,h,**kw)
class TestComposition(unittest.TestCase):
 def test_both_widths_exact_flat(self):
  for w in (256,512):
   m,t=initial(w);self.assertIsNone(read(m,t,'cobalt','visible',1)['vector'])
   self.assertEqual(m.aliases(cp.ALIAS_ACQUIRE).status,'source_and_memory_current')
   for s,c,h,y,path in [('cobalt','visible',1,'high',('cobalt','amber','sensor')),('cobalt','infrared',1,'low',('cobalt','amber','sensor')),('indigo','visible',1,'low',('indigo','jade','sensor')),('silver','visible',2,'high',('silver','cobalt','amber','sensor')),('violet','visible',1,'high',('violet','onyx','sensor'))]:
    before=m.pin();a=read(m,t,s,c,h);b=read(m,t,s,c,h,flat=True);self.assertEqual(m.pin(),before)
    self.assertEqual(a['status'],'composed_candidate_geometry_cue');self.assertEqual((a['value'],a['ordered_endpoints'],a['vector']),(y,path,b['vector']))
    self.assertEqual(a['dag']['outcomes'],b['dag']['outcomes']);self.assertEqual(a['dag']['edges'],b['dag']['edges'])
    self.assertEqual(len(a['fields']),h+1);self.assertTrue(all(f['geometry']=='recovered' and f['proof']for f in a['fields']))
    self.assertFalse(a['source_authority']);self.assertFalse(a['execution_permitted'])
 def test_convergent_competitors_never_collapse(self):
  m,t=initial();m.aliases(cp.ALIAS_ACQUIRE)
  for flat in (False,True):
   r=read(m,t,'teal','visible',1,flat=flat);self.assertEqual(r['status'],'dag_ambiguous');self.assertIsNone(r['vector'])
   o=r['dag']['outcomes'][0];self.assertEqual(len(o['complete']),3);self.assertTrue(all(b['endpoints'][-1]=='sensor'for b in o['complete']))
   self.assertEqual({b['endpoints'][1]for b in o['complete']},{'amber','jade','onyx'});self.assertIsNone(o['selected'])
   self.assertFalse(r['source_authority']);self.assertFalse(r['execution_permitted'])
 def test_local_revision_and_stale_generation(self):
  m,t=initial();m.aliases(cp.ALIAS_ACQUIRE);old=read(m,t,'silver','visible',2);h=t.fingerprint
  self.assertEqual(m.aliases(cp.ALIAS_REVISE).status,'source_and_memory_current')
  for s,c,k,y in [('cobalt','visible',1,'low'),('silver','visible',2,'low'),('cobalt','infrared',1,'low'),('indigo','visible',1,'low'),('violet','visible',1,'high')]:
   for flat in (False,True):self.assertEqual(read(m,t,s,c,k,flat=flat)['value'],y)
  new=read(m,t,'silver','visible',2);self.assertNotEqual(old['generation'],new['generation']);self.assertNotEqual(old['proof'],new['proof']);self.assertEqual(new['theta_sha'],h);self.assertEqual(new['ordered_endpoints'],('silver','cobalt','jade','sensor'))
 def test_revoke_conflict_dependent_only(self):
  m,t=initial();m.aliases(cp.ALIAS_ACQUIRE);m.aliases(cp.ALIAS_REVISE);m.revoke_alias('violet','visible')
  self.assertIsNone(read(m,t,'violet','visible',1)['vector']);self.assertEqual(read(m,t,'cobalt','visible',1)['value'],'low')
  m.conflict_alias('cobalt','visible','amber')
  for s,k in [('cobalt',1),('silver',2)]:
   r=read(m,t,s,'visible',k);self.assertEqual(r['status'],'dag_conflict');self.assertIsNone(r['vector'])
  self.assertEqual(read(m,t,'cobalt','infrared',1)['value'],'low');self.assertEqual(read(m,t,'indigo','visible',1)['value'],'low')
 def test_unknown_uncertain_incomplete(self):
  m,t=initial();m.aliases(cp.ALIAS_ACQUIRE)
  for s,c,h,u in [('cobalt','uv',1,False),('cobalt','visible',1,True),('silver','visible',1,False)]:
   for flat in (False,True):
    r=read(m,t,s,c,h,uncertain=u,flat=flat);self.assertIsNone(r['vector']);self.assertFalse(r['execution_permitted'])
 def test_calibration_source_conflict_local(self):
  m,t=initial();m.aliases(cp.ALIAS_ACQUIRE);m.writes((('quartz','visible',8,1),))
  for flat in (False,True):
   r=read(m,t,'cobalt','visible',1,flat=flat);self.assertIsNone(r['vector']);self.assertEqual(r['dag']['outcomes'][0]['status'],'composed_candidate')
   self.assertEqual(read(m,t,'indigo','visible',1,flat=flat)['value'],'low')
 def test_every_hop_geometry_or_pin_rejection(self):
  m,t=initial();m.aliases(cp.ALIAS_ACQUIRE);original=cp.hybrid_field
  for key,val in [('generation','0'*64),('proof',None),('pins',()),('identity','jade')]:
   def bad(mm,s,c,p,key=key,val=val):
    d=original(mm,s,c,p)
    if s=='cobalt' and p==cp.ALIAS:d[key]=val
    return d
   with patch.object(cp,'hybrid_field',bad):
    r=read(m,t,'cobalt','visible',1);self.assertEqual(r['status'],'edge_geometry_or_source_pin_mismatch');self.assertIsNone(r['vector'])
 def test_wrong_schema_pin_and_width(self):
  m,t=initial()
  for h in (0,3,True):
   with self.assertRaises(ValueError):read(m,t,'cobalt','visible',h)
  with self.assertRaises(ValueError):cp.compose(m,t,'0'*64,'cobalt','visible',1)
  with self.assertRaises(ValueError):cp.compose(cp.ComposedMemory.initial(512),t,t.fingerprint,'cobalt','visible',1)
