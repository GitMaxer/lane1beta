import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((ROOT/'actual.json').read_text());cls.cases=[v for r in cls.rows for v in r['attempts']]
 def test_physical(self):
  self.assertEqual(len(self.rows),3);self.assertEqual(len(self.cases),12);self.assertEqual(sum(r['physical_ticks'] for r in self.rows),2116);self.assertEqual(sum(r['route_ticks'] for r in self.rows),1864);self.assertEqual(sum(r['tail_ticks'] for r in self.rows),208)
 def test_qualified(self):
  for m in ['adaptive','frozen','shuffle']:
   self.assertEqual(sum(v['policies'][m]['arms']['correct']['field']['qualified'] for v in self.cases),8)
   self.assertFalse(any(v['policies'][m]['arms']['sham']['field']['qualified'] for v in self.cases))
 def test_strict_actual_contrast(self):
  for m,n in [('adaptive',4),('frozen',4),('shuffle',5)]:
   ps=[v['policies'][m] for v in self.cases];self.assertEqual(sum(v['arms']['correct']['field']['qualified'] and v['strict']['strict'] and v['strict']['physical_window_match'] and v['strict']['matched_contrasting_ticks']>0 for v in ps),n)
 def test_stratified_updates(self):
  for m,z,n in [('adaptive',1207,55),('frozen',1212,50),('shuffle',1148,56)]:
   arms=[a for v in self.cases for a in v['policies'][m]['arms'].values()];zones=[q for a in arms for q in a['zone_dose_strata']]
   self.assertEqual(sum(q['zero'].get('updates',0) for q in zones),z);self.assertEqual(sum(q['nonzero'].get('updates',0) for q in zones),n);self.assertEqual(sum(q['missing'].get('updates',0) for q in zones),0)
   self.assertEqual(sum(sum(a['g_updates']) for a in arms),z+n)
 def test_partial(self):
  for m,n in [('adaptive',117),('frozen',111),('shuffle',128)]:
   fs=[v['policies'][m]['arms']['correct']['field'] for v in self.cases];self.assertEqual(sum(a['observed'] for a in fs),n);self.assertEqual(sum(a['required'] for a in fs),137)
 def test_branch_exact(self):
  xs=json.loads((ROOT/'branch_actual.json').read_text());self.assertEqual(sum(x['actual_branch_reads'] for x in xs),161);self.assertEqual(max(x['max_readback_delta'] for x in xs),0)
 def test_raw_manifest(self):
  m={x['file']:x['sha256'] for x in json.loads((ROOT/'raw_manifest.json').read_text())};self.assertTrue(all(m[f"{x['seed']}.json"]==x['archive_sha'] for x in self.rows))
