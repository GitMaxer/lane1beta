import unittest,json
from pathlib import Path
from expert import score_bank,util
from shared import shared
from panel import create,full_source
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from factor import sha
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.w=create(65901,'unit');cls.p=json.loads(Path('locked.json').read_bytes())['locked']['modes']['dual']
 def test_exact_residual_reuse(self):
  for r in self.w['rows']:
   db=self.w['banks'][r['factor']];spec=self.p[r['factor']];self.assertEqual(score_bank(db,r['field'],spec),shared(db,r['field'],spec))
 def test_disagreement(self):
  # actual source-qualified clean splice, distinct expert outputs; aggregate refuses.
  xs=[score_bank(self.w['banks']['context'],r['field'],self.p['context']) for r in self.w['rows'] if r['kind']=='cross_expert_splice'];self.assertTrue(any(x['status']=='expert_disagreement' for x in xs));self.assertTrue(all(x['winner'] is None for x in xs if x['status']=='expert_disagreement'))
 def test_source_label_forge(self):
  from panel import verifyrow
  r=next(r for r in self.w['rows'] if r['label'] is not None);other=next(k for k in self.w['banks'][r['factor']] if k!=r['label'])
  with self.assertRaises(AssertionError):verifyrow(self.w,r|{'label':other},True)
 def test_revoke(self):
  w=create(65903,'unit');lineage=util.train_lineage([w]);self.assertTrue(util.lineage_live([w],lineage));r=next(r for r in w['rows'] if r['domain']=='drift' and r['label'] is not None);st=w['interface']._state();w['interface'].write((Revoke(r['supervision_pins'][0]),));self.assertFalse(util.lineage_live([w],lineage));self.assertEqual(st[1:],w['interface']._state()[1:]);self.assertNotEqual(st[0],w['interface']._state()[0]);self.assertEqual(full_source(w['interface'].owner,r['supervision']).evidence.status,'insufficient_evidence')
 def test_policy_lock(self):
  x=json.loads(Path('locked.json').read_bytes());self.assertEqual(x['sha256'],sha(x['locked']));self.assertEqual(sha(json.loads(Path('train-lineage.json').read_bytes())),x['locked']['train_lineage_sha']);self.assertEqual(sha(json.loads(Path('cal-lineage.json').read_bytes())),x['locked']['cal_lineage_sha'])
if __name__=='__main__':unittest.main()
