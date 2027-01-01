import json,unittest,os,hashlib
from pathlib import Path
from copy import deepcopy
from .audit import audit
from experiments.knowledge_core_unification.yellow.y464.append_chart import Partition
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=Path(__file__).parent;directory=os.getenv('Y466_RAW_DIRECTORY');cls.pairs=None
  if directory:
   d=Path(directory);manifest=json.loads((p/'raw_manifest.json').read_text());assert all(hashlib.sha256((d/f).read_bytes()).hexdigest()==sha for f,sha in manifest.items());cls.pairs=[(json.loads((d/f'capture_{s}.json').read_text()),json.loads((d/f'eval_{s}.json').read_text())) for s in (27571,27573,27577)]
  cls.post=[json.loads((p/f'postseal_{s}.json').read_text()) for s in (27571,27573,27577)];cls.entry=json.loads((p/'entry_refusal_27571.json').read_text())
 def test_actual_all(self):
  if self.pairs is None:self.skipTest("complete raw receipts in workspace; manifest committed")
  x=[audit(c,e) for c,e in self.pairs];self.assertEqual(sum(r['train_ticks']+r['inference_ticks'] for r in x),1116)
  for r in x:self.assertTrue(r['identity_extension']['old_code_exact'] and r['identity_extension']['context_exact'] and r['identity_extension']['same_pole_mixed_exact']);self.assertEqual(r['identity_extension']['refusals'],8);self.assertEqual(r['held_counts']['direct_margin'],{'old':2,'new':2});self.assertEqual(r['held_counts']['direct_sham'],{'old':2,'new':0});self.assertEqual(r['B_held_geometry']['ratio'],0.)
  for p in self.post:self.assertEqual(p['fit_score_sha_exact'],8);self.assertEqual(p['held_score_sha_exact'],8);self.assertTrue(all(r['correct'] and r['margin_D']>0 for r in p['held']))
 def test_entry_refusal(self):
  self.assertTrue(self.entry['zero_physical_ticks'] and self.entry['no_transport_calls'] and self.entry['rollback_exact']);self.assertEqual(len(self.entry['native_entry_refusals']),4);self.assertTrue(all(r['zero_physical_ticks'] and r['owner_rollback_exact'] and r['refused'] for r in self.entry['native_entry_refusals']))
 def test_old_code_tamper(self):
  if self.pairs is None:self.skipTest("complete raw receipts in workspace; manifest committed")
  c,e=deepcopy(self.pairs[0]);c['extension']['old_code_exact']=False
  with self.assertRaises(AssertionError):audit(c,e)
 def test_wrong_birth(self):
  if self.pairs is None:self.skipTest("complete raw receipts in workspace; manifest committed")
  c,e=deepcopy(self.pairs[0]);c['initial_entries'].append(['lab','north',7,'sense','agent',c['sources'][1]['id'],'patient'])
  with self.assertRaises(AssertionError):audit(c,e)
 def test_requalified_pin_tamper(self):
  if self.pairs is None:self.skipTest("complete raw receipts in workspace; manifest committed")
  c,e=deepcopy(self.pairs[0]);e['transport'][0]['source_pin']='0'*64
  with self.assertRaises(AssertionError):audit(c,e)
 def test_partition(self):
  if self.pairs is None:self.skipTest("complete raw receipts in workspace; manifest committed")
  for c,e in self.pairs:self.assertEqual(c['extension']['partition_sha'],Partition().digest)
if __name__=='__main__':unittest.main()

def test_frozen_verified_summary():
 p=Path(__file__).parent;a=json.loads((p/'audit_all.json').read_text());assert len(a)==3 and sum(r['train_ticks']+r['inference_ticks'] for r in a)==1116
 for r in a:
  assert all(r['identity_extension'][k] for k in ('old_code_exact','context_exact','same_pole_mixed_exact')) and r['identity_extension']['refusals']==8
  assert r['held_counts']['direct_margin']=={'old':2,'new':2} and r['held_counts']['direct_sham']=={'old':2,'new':0}
