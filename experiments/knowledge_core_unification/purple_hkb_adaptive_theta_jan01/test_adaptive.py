import unittest,json
from pathlib import Path
from panel import create,verifyrow,dataset,full_source
from adaptive import train_lineage,lineage_live,baseline,query
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from factor import sha
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.w=create(64901,'unit');cls.r=next(r for r in cls.w['rows'] if r['label'] is not None)
 def test_valid(self):self.assertTrue(verifyrow(self.w,self.r,True))
 def test_wrong_label(self):
  labels=list(self.w['banks'][self.r['factor']]);x=self.r|{'label':next(z for z in labels if z!=self.r['label'])}
  with self.assertRaises(AssertionError):verifyrow(self.w,x,True)
 def test_missing_receipt(self):
  with self.assertRaises(AssertionError):verifyrow(self.w,self.r|{'supervision_pins':()},True)
 def test_forged_receipt(self):
  with self.assertRaises(AssertionError):verifyrow(self.w,self.r|{'supervision_pins':self.r['pins']},True)
 def test_revoke(self):
  w=create(64903,'unit');p=train_lineage([w]);self.assertTrue(lineage_live([w],p));r=next(r for r in w['rows'] if r['label'] is not None);state=w['interface']._state();w['interface'].write((Revoke(r['supervision_pins'][0]),));self.assertFalse(lineage_live([w],p));self.assertEqual(w['interface']._state()[1:],state[1:]);self.assertNotEqual(w['interface']._state()[0],state[0]);self.assertEqual(full_source(w['interface'].owner,r['supervision']).evidence.status,'insufficient_evidence')
 def test_locked(self):
  x=json.loads(Path('locked.json').read_bytes());self.assertEqual(sha(x['locked']),x['sha256']);theta,_=baseline();m=x['locked']['modes']['local'];self.assertEqual(tuple(m['role']['weights']),tuple(theta.weights['role']));self.assertEqual(m['role']['alpha'],0)
if __name__=='__main__':unittest.main()
