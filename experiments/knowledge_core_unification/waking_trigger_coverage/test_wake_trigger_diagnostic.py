"""Pure detached fixtures; no model, checkpoint, owner or native claims."""
import copy, unittest
from wake_trigger_diagnostic import Scope, audit_wake_trigger

H=lambda c:c*64
S=Scope(H('a'),H('b'),10,H('c'),H('d'),30)
ROSTER={"old-a":H("e"),"old-b":H("f")}
def observation(k,r,status="EXACT_EOS"):
    x=dict(key=k,source=ROSTER[k],owner=S.prior_owner,projector=S.prior_projector,tick=10,split="train",kind="NATIVE_FREE_WAKE",receipt=H(r),status=status)
    if status=="EXACT_EOS":x["positions"]=[dict(position=0,role="CONTENT",feature=H('1'),margin=1.),dict(position=1,role="STOP",feature=H('2'),margin=2.)]
    return x
def rescore(k,r,margin=-.1):
    return dict(key=k,source=ROSTER[k],owner=S.current_owner,projector=S.current_projector,tick=30,split="train",kind="DETACHED_SAME_FEATURE_RESCORE",receipt=H(r),positions=[dict(position=0,role="CONTENT",feature=H('1'),margin=margin),dict(position=1,role="STOP",feature=H('2'),margin=2.)])
def data():
    return [observation("old-a","3"),observation("old-b","4","UNAVAILABLE")],[rescore("old-a","5")],{"old-a":[2],"old-b":[8]}, {"prior":{"old-a":[1.,2.]},"current":{"old-a":[-.1,2.]},"degraded":["old-a"],"skip":None}
class WitnessTest(unittest.TestCase):
    def go(self,*args):return audit_wake_trigger(S,ROSTER,*args)
    def test_wake_observation_survives_stored_dedup_without_rewriting(self):
        p,c,t,claim=data();frozen=copy.deepcopy((p,c,t,claim));r=self.go(p,c,t,claim)
        self.assertEqual(r["status"],"MATCHED_INTERFERENCE_DIAGNOSTIC")
        self.assertEqual(r["stale_but_observed"],["old-a"]);self.assertEqual(r["verified_degraded"],["old-a"])
        self.assertEqual(r["observed_nonexact"]["UNAVAILABLE"],["old-b"])
        self.assertEqual((p,c,t,claim),frozen)
    def test_no_signal_cannot_skip_true_negative_rescore(self):
        p,c,t,claim=data();claim["degraded"]=[];claim["current"]["old-a"]=[1.,2.];claim["skip"]="no_signal"
        r=self.go(p,c,t,claim);self.assertEqual(r["status"],"INCONSISTENT_TRIGGER_COVERAGE")
    def test_omitted_old_key_is_not_coverage(self):
        p,c,t,claim=data();claim.update(prior={},current={},degraded=[])
        self.assertEqual(self.go(p,c,t,claim)["status"],"INCONSISTENT_TRIGGER_COVERAGE")
    def test_missing_current_evidence_even_when_claim_no_signal(self):
        p,c,t,claim=data();claim["current"]["old-a"]=[1.,2.]
        r=self.go(p,[],t,claim);self.assertFalse(r["complete"]);self.assertEqual(r["missing_rescore"],["old-a"])
    def test_missing_previous_panel_never_inferred_from_bank(self):
        p,c,t,claim=data();r=self.go(p[:1],c,t,claim)
        self.assertEqual(r["status"],"ABSTAIN_INCOMPLETE_WITNESS");self.assertEqual(r["missing_prior"],["old-b"])
    def test_no_event_cannot_supply_pair(self):
        p,c,t,claim=data()
        p[1]["positions"]=p[0]["positions"]
        with self.assertRaises(ValueError):self.go(p,c,t,claim)
        p,c,t,claim=data();c.append(rescore("old-b","6"))
        with self.assertRaises(ValueError):self.go(p,c,t,claim)
    def test_wrong_role_feature_source_owner_projector_clock(self):
        for name,value in (("role","STOP"),("feature",H("9")),("margin",float("nan")),("position",True)):
            p,c,t,claim=data();c[0]["positions"][0][name]=value
            with self.assertRaises(ValueError):self.go(p,c,t,claim)
        for name,value in (("split","heldout"),("source",H("9")),("owner",H("9")),("projector",H("9")),("tick",29)):
            p,c,t,claim=data();c[0][name]=value
            with self.assertRaises(ValueError):self.go(p,c,t,claim)
    def test_replay_duplicate_invalid_clocks(self):
        p,c,t,claim=data();c[0]["receipt"]=p[1]["receipt"]
        with self.assertRaises(ValueError):self.go(p,c,t,claim)
        p,c,t,claim=data();p.append(copy.deepcopy(p[0]))
        with self.assertRaises(ValueError):self.go(p,c,t,claim)
        p,c,t,claim=data();t["old-a"]=[11]
        with self.assertRaises(ValueError):self.go(p,c,t,claim)
    def test_exact_fresh_and_correct_no_trigger(self):
        p,c,t,claim=data();c[0]["positions"][0]["margin"]=.1;t["old-a"]=[10]
        claim.update(current={"old-a":[.1,2.]},degraded=[],skip="no_signal")
        r=self.go(p,c,t,claim);self.assertEqual(r["status"],"MATCHED_INTERFERENCE_DIAGNOSTIC")
        self.assertEqual(r["stale_but_observed"],[]);self.assertEqual(r["verified_degraded"],[])
    def test_claim_nan_and_duplicate_degradation_not_valid(self):
        p,c,t,claim=data();claim["prior"]["old-a"][0]=True
        with self.assertRaises(ValueError):self.go(p,c,t,claim)
        p,c,t,claim=data();claim["degraded"]*=2
        with self.assertRaises(ValueError):self.go(p,c,t,claim)
if __name__=="__main__":unittest.main()
