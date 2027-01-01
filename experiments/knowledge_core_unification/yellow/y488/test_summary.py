import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.rows=json.loads((ROOT/'actual.json').read_text());cls.full=next(r for r in cls.rows if r['seed']==27567);cls.pre=[r for r in cls.rows if r['seed']!=27567]
 def test_counts(self):
  self.assertEqual(sum(r['physical_ticks'] for r in self.rows),1848);self.assertEqual(sum(r['native_attempts'] for r in self.rows),28);self.assertEqual(sum(r['score_rows'] for r in self.rows),32)
 def test_no_proposals(self):
  runs=[a['carrier'] for c in self.full['cases'] for a in c['arms'].values()]+[r['preflight'] for r in self.pre];self.assertEqual(len(runs),26);self.assertEqual(sum(r['counts']['actual_events'] for r in runs),1141);self.assertEqual(sum(r['counts']['score_refusal'] for r in runs),3328);self.assertTrue(all(r['physical_ticks']==64 and r['counts']['accepted']==0 and r['spent']==[0,1] and r['field']['observed']==0 for r in runs))
 def test_no_false_eos_or_field(self):
  for c in self.full['cases']:
   self.assertTrue(c['lexical']['correct'] and c['lexical']['eos'])
   for a in c['arms'].values():self.assertTrue(a['empty'] and not a['eos'] and not a['first_eventful'] and not a['field_transport'])
 def test_refused_denominators(self):
  self.assertEqual(sum(r['prospective_refusal']['planned_speech_arms'] for r in self.pre),56);self.assertTrue(all(r['native_attempts']==0 and not r['cases'] and r['prospective_refusal']['no_efficacy_claim'] for r in self.pre))
 def test_no_contrast(self):
  for c in self.full['cases']:
   for a in c['strict'].values():self.assertTrue(a['strict'] and a['matched_contrasting_ticks']==0 and a['carrier_end_match'] and a['carrier_rng_match'])
 def test_manifest(self):
  m={r['file']:r['sha256'] for r in json.loads((ROOT/'raw_manifest.json').read_text())};self.assertTrue(all(m[f"actual_{r['seed']}.json"]==r['raw_sha'] for r in self.rows))
