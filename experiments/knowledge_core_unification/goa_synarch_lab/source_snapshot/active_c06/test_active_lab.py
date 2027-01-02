import unittest
import numpy as np
from active_lab import *
class Tests(unittest.TestCase):
    def setUp(self):
        self.a,self.t,self.s=generate(np.random.default_rng(42),10,"partial")
    def test_sensor_verifier(self):
        self.assertEqual(verify((P,0,VERSION),(P,1,VERSION)),(P,"agreed"))
        self.assertEqual(verify((P,0,VERSION),(N,1,VERSION)),(U,"disagree"))
        self.assertEqual(verify((P,0,VERSION),(P,0,VERSION)),(U,"aliased"))
        self.assertEqual(verify((P,0,"old"),(P,1,VERSION)),(U,"stale"))
        self.assertEqual(verify((U,0,VERSION),(P,1,VERSION)),(U,"absent"))
    def test_budget_and_immutability(self):
        original=self.a.copy()
        for p in POLICIES:
            for ad in (True,False):
                port=Port(self.a,self.t,self.s,7,"clean");r=execute(self.a,port,p,ad)
                self.assertEqual(port.calls,16);self.assertTrue(np.array_equal(original,self.a))
                self.assertTrue(np.array_equal(self.a[self.a!=U],r["overlay"][self.a!=U]))
                ps=[o["pair"] for o in r["observations"] if o["pair"] is not None];self.assertEqual(len(set(ps)),len(ps))
                self.assertEqual(evaluate(self.a,self.t,r)["false_attestations"],0)
    def test_stale_alias_refusal(self):
        base=solver(self.a,"clique",100000)
        for mode in ("aliased","stale_marked"):
            r=execute(self.a,Port(self.a,self.t,self.s,7,mode),"plex2")
            self.assertTrue(np.array_equal(r["overlay"],self.a));self.assertEqual(r["final"]["group"],base["group"])
            self.assertTrue(all(o["accepted"]==U for o in r["observations"]))
    def test_static_first_action_and_sensor_replay(self):
        for p in POLICIES:
            a=execute(self.a,Port(self.a,self.t,self.s,7,"clean"),p,True)
            b=execute(self.a,Port(self.a,self.t,self.s,7,"clean"),p,False)
            self.assertEqual(a["observations"][0],b["observations"][0])
            aa={tuple(o["pair"]):o["values"] for o in a["observations"] if o["pair"] is not None}
            for o in b["observations"]:
                if o["pair"] is not None and tuple(o["pair"]) in aa:self.assertEqual(o["values"],aa[tuple(o["pair"])])
    def test_no_unknown_pad(self):
        a=np.ones((5,5),np.int8);t=a.astype(bool)
        p=Port(a,t,t,7,"clean");r=execute(a,p,"quasi80")
        self.assertEqual(p.calls,16);self.assertTrue(all(o["pair"] is None for o in r["observations"]))
        self.assertEqual(r["final"]["group"],tuple(range(5)))
    def test_fit_policy_is_visible_only(self):
        a,b=fit_policy(np.random.default_rng(9),8,2);self.assertIn(a,POLICIES);self.assertEqual(len(b[a]),8)
    def test_rank_does_not_consume_sensor(self):
        port=Port(self.a,self.t,self.s,9,"clean");q,w=rank(self.a,set(),"plex2")
        self.assertEqual(port.calls,0);self.assertLessEqual(w["states"],384);self.assertLessEqual(w["pairs"],1024)
        self.assertTrue(all(self.a[p]==U for p in q))
    def test_independent_current_observations_can_conflict(self):
        # synthetic attestation consensus can still lie by common cause, explicitly not truth 
        self.assertEqual(verify((P,0,VERSION),(P,1,VERSION))[0],P)
        self.assertEqual(verify((N,0,VERSION),(P,1,VERSION))[0],U)
if __name__=="__main__":unittest.main()
