import json,unittest,copy
from run_g13c_native import PACKET,cohorts,SEED
from test_source_qualified_dedup import ActualMethodFixture,ledger,SOURCE
from source_qualified_dedup import G13cScope
from audit_g13c_native import decision_audit
class Contract(unittest.TestCase):
 def test_preregistered_exact_source_cohorts(self):
  p=json.loads(PACKET.read_text());w,e=cohorts(p);self.assertEqual(len(w),12);self.assertEqual(len(e),12);self.assertEqual({r['group']for r in w},set(range(6)));self.assertEqual({r['group']for r in e},set(range(6)));self.assertFalse({r['source_id']for r in w}&{r['source_id']for r in e});self.assertTrue(all(r['bits'][1:]==[0,0]for r in w));self.assertTrue(all(r['bits'][1:]==([1,0]if r['group']%2==0 else[0,1])for r in e));self.assertEqual(SEED,3659)
 def test_independent_predicate_replay_fixture(self):
  for mode in ('stock','source_qualified','fixed_threshold','order_sham','deranged_authority'):
   c=ActualMethodFixture(SOURCE);l=ledger(SOURCE);logs=[]
   with G13cScope(c,SOURCE,l,logs.append,mode).scope():c.run()
   audit=decision_audit(SOURCE,logs,l,mode)
   if mode in ('source_qualified','fixed_threshold','order_sham'):self.assertEqual(audit['preserved'],1)
   elif mode=='deranged_authority':self.assertEqual(audit['rejected'],1)
   else:self.assertEqual(audit,{})
   if mode=='source_qualified':
    z=copy.deepcopy(logs);r=next(x for x in z if x['stage']=='g13c_duplicate_decision');r['actual_duplicate']=True
    with self.assertRaises(RuntimeError):decision_audit(SOURCE,z,l,mode)
if __name__=='__main__':unittest.main()
