"""Synthetic retry preflight/recheck guards; no owner or actual outcome."""
import copy,unittest
from audit_retry import verify_preflight,verify_recheck_payload
from audit_badge import direct_criteria
from test_audit_badge import fixture_direct
class TestRetry(unittest.TestCase):
 def test_no_W_clock_change(self):
  old=dict(owner='old',W='W',tick=1920);r=dict(owner_before='old',owner_after='new',W='W',tick=1920,changed_runtime_fields=[dict(field='observed-cache',before='a',after='b')]);self.assertEqual(verify_preflight(r,old)['owner_after'],'new')
  r['W']='changed'
  with self.assertRaisesRegex(RuntimeError,'invariant W/clock'):verify_preflight(r,old)
 def test_actual_payload_parity_refuses_score_change(self):
  r=dict(actual={'ids':[1,50256]},ranks=[{'score_sha':'x'}],receipts=[{'event':True}],events=[{'read_sha':'a'}],exact=True);y=copy.deepcopy(r);self.assertTrue(verify_recheck_payload(r,y));y['ranks'][0]['score_sha']='tampered'
  with self.assertRaisesRegex(RuntimeError,'parity'):verify_recheck_payload(r,y)
 def test_new_owner_component_receipt_not_stale(self):
  inv,pristine,after=fixture_direct()
  for k in ('R00-0','R00-1'):after[k]['exact']=True
  old,_=direct_criteria(inv,pristine,after);new_after=copy.deepcopy(after)
  for v in new_after.values():v['owner_after']='new-owner'
  new,_=direct_criteria(inv,pristine,new_after);self.assertEqual(set(old),set(new));self.assertEqual(old['R00'][0],new['R00'][0]);self.assertNotEqual(old['R00'][1],new['R00'][1])
if __name__=='__main__':unittest.main(verbosity=2)
