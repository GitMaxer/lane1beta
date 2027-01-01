import unittest,json
from live_gate import issue
from expert import util
from panel import create
from factor import sha
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from pathlib import Path
class LiveTest(unittest.TestCase):
 def test_fail_closed(self):
  # Independent unit-world source lineage, existing frozen weights only as fixture.
  train=[create(65907,'unit')];cal=[create(65911,'unit')];query=create(65913,'unit');tr=util.train_lineage(train);ca=util.train_lineage(cal);policy=json.loads(Path('locked.json').read_bytes())['locked']|dict(train_lineage_sha=sha(tr),cal_lineage_sha=sha(ca));pin=sha(policy);r=next(r for r in query['rows'] if r['factor']=='context' and r['kind']=='clean');a=issue(train,cal,tr,ca,policy,query,r,pin);self.assertIn(a['status'],('candidate_only','expert_disagreement','no_qualified_expert'));self.assertFalse(a['source_authority']);self.assertFalse(a['execution_permitted']);self.assertEqual(a['state'],query['interface']._state());
  missing=query|{'banks':query['banks']|{'context':dict(list(query['banks']['context'].items())[:-1])}};self.assertEqual(issue(train,cal,tr,ca,policy,missing,r,pin)['status'],'incomplete_descriptor_roster');self.assertEqual(issue(train,cal,tr,ca,policy,query,r,'bad')['status'],'untrusted_policy_or_lineage')
  rr=next(x for x in train[0]['rows'] if x['domain']=='drift' and x['label'] is not None);train[0]['interface'].write((Revoke(rr['supervision_pins'][0]),));self.assertEqual(issue(train,cal,tr,ca,policy,query,r,pin)['status'],'training_or_calibration_source_changed')
if __name__=='__main__':unittest.main()
