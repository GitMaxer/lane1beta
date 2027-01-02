import os,unittest
from dataclasses import replace
from experiments.knowledge_core_unification.goa_yellow.typed_advisory_budgeted import *
from experiments.knowledge_core_unification.goa_yellow.typed_voi_advisory import advise_current_fixture_voi
from experiments.knowledge_core_unification.goa_yellow.typed_voi_post_shared import SHARED_ACTION_RESERVE
from experiments.knowledge_core_unification.goa_yellow.test_typed_voi_advisory import Typed as _Fixture
class BudgetedAdvisoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _Fixture.setUpClass();cls.f=_Fixture()
    def args(self,zero=False):
        w,p,ls,pin,qs,req,keys=self.f.make(zero);a=self.f.issue(w,p,req,keys)
        return w,p,ls,pin,qs,req,keys,dict(pin=pin,laws=ls,queries=qs,menu_authority=a.authority,policy_bytes=self.f.policy)
    def test_exact_static_and_frozen_boundary(self):
        w,p,ls,pin,qs,req,keys,kw=self.args()
        static=advise_current_fixture_voi(self.f.b,w,**kw,budget=8192,mode='filtered_static')
        frozen=advise_current_fixture_voi(self.f.b,w,**kw,budget=8192,mode='filtered_frozen')
        self.assertTrue(static.actual_current_demand_checked and frozen.actual_current_demand_checked)
        self.assertGreater(frozen.work,static.work)
        for cap in range(static.work+SHARED_ACTION_RESERVE-1,frozen.work+SHARED_ACTION_RESERVE+2):
            z=advise_budgeted_fixture_voi(self.f.b,w,**kw,budget=cap,post_grant=SHARED_ACTION_RESERVE)
            want='filtered_frozen' if cap>=frozen.work+SHARED_ACTION_RESERVE else 'filtered_static'
            self.assertEqual(z.used_mode,want)
            ref=advise_current_fixture_voi(self.f.b,w,**kw,budget=cap,mode=want)
            self.assertEqual(z.advice,ref);self.assertEqual(z.post_admissible,cap>=static.work+SHARED_ACTION_RESERVE)
            self.assertFalse(z.legacy_standalone_equivalent_feature)
    def test_shared_exact_legacy_features_and_actual_cost(self):
        for zero in (False,True):
            w,p,ls,pin,qs,req,keys,kw=self.args(zero)
            old={m:advise_current_fixture_voi(self.f.b,w,**kw,budget=8192,mode=m) for m in ('filtered_static','filtered_frozen')}
            new={m:advise_shared_fixture_voi(self.f.b,w,**kw,budget=8192,mode=m,post_grant=SHARED_ACTION_RESERVE) for m in old}
            for m in old:
                x,y=old[m],new[m];self.assertTrue(y.advice.actual_current_demand_checked,y.advice.reason)
                self.assertEqual(x.work-y.work,832)
                self.assertEqual((x.features,x.baseline_index,x.suggested_index,x.switched,x.status,x.reason,x.cost.selection),(y.advice.features,y.advice.baseline_index,y.advice.suggested_index,y.advice.switched,y.advice.status,y.advice.reason,y.advice.cost.selection))
                self.assertTrue(y.legacy_standalone_equivalent_feature and y.shared_declaration)
            s,f=new.values()
            for cap in range(s.work+SHARED_ACTION_RESERVE-1,f.work+SHARED_ACTION_RESERVE+2):
                z=advise_shared_fixture_voi(self.f.b,w,**kw,budget=cap,mode='budget_admissible',post_grant=SHARED_ACTION_RESERVE)
                want='filtered_frozen' if cap>=f.work+SHARED_ACTION_RESERVE else 'filtered_static'
                self.assertEqual(z.used_mode,want);ref=advise_shared_fixture_voi(self.f.b,w,**kw,budget=cap,mode=want,post_grant=SHARED_ACTION_RESERVE)
                self.assertEqual(z.advice,ref.advice);self.assertEqual(z.post_admissible,cap>=s.work+SHARED_ACTION_RESERVE)
    def test_refusal_and_no_partial_authority(self):
        w,p,ls,pin,qs,req,keys,kw=self.args()
        for cap in (0,1,16,128,512,1024,1800):
            z=advise_shared_fixture_voi(self.f.b,w,**kw,budget=cap,mode='budget_admissible',post_grant=SHARED_ACTION_RESERVE)
            self.assertLessEqual(z.work,cap)
            if not z.advice.actual_current_demand_checked:
                self.assertIsNone(z.advice.offer);self.assertFalse(z.advice.features or z.post_admissible)
        stale=replace(pin,catalog_digest='0'*64)
        for bad in (dict(kw,pin=stale),dict(kw,queries=qs[:2]),dict(kw,menu_authority=None)):
            z=advise_shared_fixture_voi(self.f.b,w,**bad,budget=8192,mode='budget_admissible',post_grant=SHARED_ACTION_RESERVE)
            self.assertFalse(z.advice.actual_current_demand_checked);self.assertFalse(z.advice.features or z.post_admissible)
        with self.assertRaises(ValueError):advise_budgeted_fixture_voi(self.f.b,w,**kw,budget=8192,post_grant=0)
if __name__=='__main__':unittest.main()
