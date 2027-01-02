import unittest,hashlib
from dataclasses import replace
import numpy as np
from .gtdb_navigation import (METHODS,checked_prefix,encode,encode_array,prefix_fingerprint,fingerprint56,
    ObservedPrefixInventory,audit_fingerprints,retagged_alias,perturb,navigation_scores,score_dimensions)
from .benchmark_gtdb_navigation import load_policy,split_lineages,evaluate,select,CAL_REGIMES
from ziwago.memory.native_knowledge_core import HarmonicCode

def lineages():
    return tuple(('d__Archaea',f'p__p{i//24}',f'c__c{i//12}',f'o__o{i//6}',f'f__f{i//3}',f'g__g{i//2}',f's__s{i}')for i in range(72))

class GTDBNavigationTests(unittest.TestCase):
 def test_c64_exact_roles_and_locality(self):
  p=lineages()[0]
  for mode in METHODS:
   c=encode(p,mode,110901);self.assertIsInstance(c,HarmonicCode)
   self.assertEqual(tuple(f.shape[0]for f in c.fields),(24,24,16))
   self.assertEqual(sum(f.nbytes for f in c.fields),256)
   for f in c.fields:self.assertAlmostEqual(float(np.linalg.norm(f)),1.,places=6)
   np.testing.assert_array_equal(encode_array(p,mode,110901),encode_array(p,mode,110901))
   if mode!='global_hdc':
    np.testing.assert_array_equal(encode(p[:3],mode,110901).fields[0],c.fields[0])
    np.testing.assert_array_equal(encode(p[:5],mode,110901).fields[1],c.fields[1])
   z=perturb(encode_array(p,mode,110901),p,5,'full',17,'phase_2pi');np.testing.assert_allclose(z,encode_array(p,mode,110901),atol=1e-7)
  self.assertEqual(score_dimensions('rank_slots',5),48);self.assertEqual(score_dimensions('role_hdc',4),48)
 def test_56_byte_authority_source_guards(self):
  p=lineages()[0];h=hashlib.sha256(b'GEO11:prefix-fingerprint:v1\0'+';'.join(p).encode()).digest()
  self.assertEqual(prefix_fingerprint(p),int.from_bytes(h[:8],'little')or 1);self.assertEqual(len(fingerprint56(p)),56)
  self.assertGreater(audit_fingerprints(lineages()),72)
  inv=ObservedPrefixInventory(lineages(),5,'a'*64);pin=inv.issue(p[:5]);i=inv.position(p[:5]);self.assertTrue(inv.qualify(pin,i));self.assertFalse(inv.qualify(pin,(i+1)%len(inv.prefixes)))
  alias=retagged_alias(p[:5]);self.assertNotEqual(alias,p[:5])
  with self.assertRaises(ValueError):inv.issue(alias)
  with self.assertRaises(ValueError):inv.qualify(replace(pin,prefix=alias,fingerprint=fingerprint56(alias)),i)
  other=ObservedPrefixInventory(lineages(),5,'a'*64)
  with self.assertRaises(ValueError):inv.qualify(other.issue(p[:5]),i)
  with self.assertRaises(ValueError):checked_prefix((p[1],p[0]))
 def test_same_inventory_rank_and_noise_control(self):
  rows=lineages();inv=ObservedPrefixInventory(rows,5,'a'*64);queries=rows[::3];targets=[inv.position(q[:5])for q in queries]
  for method in METHODS:
   c=np.stack([encode_array(p,method,110901)for p in inv.prefixes]);q=np.stack([encode_array(p[:5],method,110901)for p in queries])
   scores=navigation_scores(method,5,c,q);self.assertEqual(scores.shape,(len(c),len(q)))
   for j,i in enumerate(targets):self.assertGreaterEqual(float(scores[i,j]),float(scores[:,j].max())-1e-6)
   noise=np.stack([perturb(v,p,5,'prefix',110901,'noise:0.25')for v,p in zip(q,queries)])
   np.testing.assert_allclose(np.linalg.norm(noise-q,axis=1)/np.linalg.norm(q,axis=1),.25,atol=1e-6)
  c=np.stack([encode_array(p,'rank_slots',110901)for p in inv.prefixes]);q=np.stack([encode_array(p,'rank_slots',110901)for p in queries]);scores=navigation_scores('rank_slots',5,c,q)
  self.assertEqual(list(np.argmax(scores,axis=0)),targets)
 def test_locked_small_inventory_and_cal_selection(self):
  p=load_policy();self.assertIn('256 bytes',p['budget'])
  fit,cal,held=split_lineages(lineages(),5,110901)
  self.assertFalse(set(fit)&set(held));self.assertFalse({x[:5]for x in fit}&{x[:5]for x in held})
  c=evaluate(cal,'a'*64,5,110901,1,CAL_REGIMES);s=select(c)
  self.assertIn(s['control'],METHODS[:3]);self.assertIn(s['fpe'],METHODS[3:])
  for z in c['depths']:
   self.assertEqual(z['exact_source_oracle']['exact'],z['queries'])
   for row in z['methods'].values():
    for m in row['modes'].values():
     for x in m['regimes'].values():self.assertEqual(x['false_accepted'],0)
