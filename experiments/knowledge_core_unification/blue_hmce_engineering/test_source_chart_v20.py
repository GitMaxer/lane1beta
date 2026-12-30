import unittest,numpy as np,torch
from source_chart_v20 import *
REFS=('Alice','Daniel','James','Sophie')
def key(ref,role):return ('observed_badge_role',role,ref)
class T(unittest.TestCase):
 def test_stable_identity_and_antipodal_role(self):
  for mode in MODES:
   c=Chart(REFS,mode)
   for ref in REFS:
    a,b=c.direction(key(ref,'sender')),c.direction(key(ref,'recipient'));self.assertAlmostEqual(float(a@b),.5,places=10);self.assertAlmostEqual(float(a@c._identity(ref)),.75**.5,places=10);self.assertTrue(np.allclose((a+b)/2,.75**.5*c._identity(ref),atol=1e-10))
 def test_adaptive_observed_bridge_and_sham(self):
  cs=[Chart(REFS,m)for m in MODES];g=torch.Generator().manual_seed(971);data=[(torch.randn(64,generator=g),key(ref,role))for ref in REFS for role in ROLES]
  for q,k in data:
   for c in cs:
    out,r=c.transport(q,k,training=True);self.assertAlmostEqual(r['angle'],.35,places=6);self.assertIsNotNone(r['observation'])
  self.assertTrue(all(c.summary()['observed']==8 and c.summary()['complete_identities']==4 for c in cs));self.assertTrue(all(c.summary()['role_identity_overlap']<1e-10 for c in cs))
  self.assertNotEqual(cs[1].summary()['base_role_sha'],cs[1].summary()['adapted_role_sha']);self.assertNotEqual(cs[1].summary()['adapted_role_sha'],cs[2].summary()['adapted_role_sha']);self.assertEqual(cs[0].summary()['identity_sha'],cs[1].summary()['identity_sha']);self.assertNotEqual(hash_array(cs[0].direction(data[0][1])),hash_array(cs[1].direction(data[0][1])))
  for c in cs:
   before=c.digest();_,r=c.transport(data[0][0],data[0][1]);self.assertEqual(c.digest(),before);self.assertIsNone(r['observation'])
 def test_unknown_zero_and_held_refuse_learning(self):
  c=Chart(REFS,'factorized_adaptive');q=torch.ones(64);before=c.digest();out,r=c.transport(q,key('Hugo','sender'));self.assertIs(out,q);self.assertEqual(c.digest(),before);self.assertFalse(r['identity_authority'])
  with self.assertRaises(RuntimeError):c.transport(q,key('Hugo','sender'),training=True)
  with self.assertRaises(RuntimeError):c.observe(q,key('Alice','sender'),training=False)
  out,r=c.transport(q*0,key('Alice','sender'),training=True);self.assertEqual(r['status'],'zero_no_cue');self.assertEqual(c.digest(),before)
 def test_fixed_passive_stats_no_change_direction(self):
  c=Chart(REFS,'factorized_fixed');k=key('Alice','sender');d=c.direction(k).copy()
  c.observe(torch.arange(64,dtype=torch.float32),k,training=True);c.observe(torch.arange(64,dtype=torch.float32).roll(8),key('Alice','recipient'),training=True);self.assertTrue(np.array_equal(d,c.direction(k)));self.assertEqual(c.summary()['observed'],2)
 def test_duplicate_roster_refused(self):
  from types import SimpleNamespace
  data=[SimpleNamespace(split='train',key=key(ref,role))for ref in REFS for role in ROLES]
  self.assertEqual(source_chart_keys(data,lambda s:s.key),REFS)
  with self.assertRaises(RuntimeError):source_chart_keys(data+[data[0]],lambda s:s.key)
 def test_degenerate_candidate_is_atomic(self):
  c=Chart(REFS,'factorized_fixed');k=key('Alice','sender');q=torch.from_numpy(c.direction(k).astype(np.float32));before=c.digest()
  # Float32 rounding may leave tangent slightly >1e-8; use injected exact matching direction.
  d=np.asarray(q,dtype=np.float64);d=d/np.linalg.norm(d);c.direction=lambda k:d
  with self.assertRaises(RuntimeError):c.transport(q,k,training=True)
  self.assertEqual(c.digest(),before)
if __name__=='__main__':unittest.main()
