"""Portable independently audited native summary; raw archive hash manifests."""
import json
from pathlib import Path
from unittest import TestCase
ROOT=Path(__file__).parent
class Summary(TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((ROOT/'actual.json').read_text());cls.cases=[r for o in cls.rows for r in o['records']]
 def test_physical(self):
  self.assertEqual(len(self.rows),3);self.assertEqual(sum(r['physical_ticks'] for r in self.rows),1464);self.assertEqual(len(self.cases),12);self.assertTrue(all(r['physical_pair_qualified'] for r in self.cases))
  self.assertTrue(all(r['physical_positive']+r['structural_zeros']==256 for r in self.cases));self.assertEqual(sum(r['shifted_slots'] for r in self.cases),2)
 def test_arms(self):
  def count(mode,phase=None):return sum(a['correct'] and a['eos'] for c in self.cases if phase is None or c['phase']==phase for a in c['arms'] if a['mode']==mode)
  self.assertEqual([count(m) for m in ['extra_lexical','carrier_lexical','measured','mask_only','neutral','sham']],[8,8,8,4,6,5])
  self.assertEqual([count(m,'B') for m in ['extra_lexical','carrier_lexical','measured','mask_only','neutral','sham']],[2,2,2,0,0,0])
  self.assertTrue(all(c['lexical']['correct'] and c['lexical']['eos'] for c in self.cases))
 def test_downstream_exact_cue(self):
  self.assertTrue(all(a['stock_pole_exact'] and a['original_mixed_exact'] and not a['first_row_exact'] for c in self.cases for a in c['arms'] if a['mode'] in ('extra_lexical','carrier_lexical')))
 def test_mask_is_distinct(self):
  self.assertTrue(all(c['measured_mask_cue_l2']>0 and c['measured_mask_decoder_l2']>0 for c in self.cases))
 def test_source_field_receipts(self):
  for c in self.cases:
   for a in c['arms']:
    if a['mode'] in ('measured','mask_only','carrier_lexical','neutral'):
     self.assertEqual(a['receipt_status'],'qualified_support_assisted');self.assertEqual(a['physically_observed'],c['physical_positive']);self.assertEqual(a['declared_structural_zeros'],c['structural_zeros']);self.assertLessEqual(a['field_error'],1e-4)
    elif a['mode']=='sham':self.assertEqual(a['receipt_status'],'refused');self.assertFalse(a['transport'])
 def test_manifest(self):
  manifest=json.loads((ROOT/'raw_manifest.json').read_text());self.assertEqual([r['sha256'] for r in manifest],[r['raw_sha'] for r in self.rows])


def test_native_joint_module_import():
 from experiments.knowledge_core_unification.yellow.y479.joint import prepare_joint
 assert callable(prepare_joint)
