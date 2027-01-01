import json,unittest
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
root=Path(__file__).parent
c=json.loads((root/'cal_seal.json').read_text());r=json.loads((root/'summary.json').read_text())
def body(x):return digest({k:v for k,v in x.items() if k!='sha'})==x['sha']
class Tests(unittest.TestCase):
 def test_original_seal(self):
  self.assertTrue(body(c));self.assertTrue(body(r));self.assertEqual(r['cal_seal_sha'],c['sha']);self.assertEqual(len(c['grid']),12);self.assertEqual(c['config'],dict(eta=.3,retention=.9,mode='genuine'))
 def test_real_state_changes_no_new_ticks(self):
  for key,n in [('cal_controls',76),('held_controls',86)]:
   x=r[key];self.assertEqual(x['genuine']['updates'],n);self.assertEqual(x['genuine']['changed_values'],n);self.assertEqual(x['genuine']['double'],n);self.assertEqual(x['genuine']['groups'],1024);self.assertEqual(x['no_update']['updates'],0);self.assertEqual(x['no_update']['owner_balanced'],x['genuine']['baseline']['frob']);self.assertEqual(x['genuine']['support']['fp']+x['genuine']['support']['fn'],0)
  self.assertEqual(r['additional_ticks'],0);self.assertFalse(r['physical_authority']);self.assertFalse(r['causal_effect'])
 def test_negative_gate(self):
  self.assertTrue(r['held_qualification_y573_refused']);self.assertEqual(r['held_owner_gate']['pairs']['28441'],1);self.assertEqual(r['potential']['held_nll_wins'],3);self.assertLess(r['potential']['held_relative_kl_improvement'],0);self.assertFalse(r['potential']['passed']);self.assertEqual(r['status'],'retrospective_no_predeclared_potential')
if __name__=='__main__':unittest.main()
