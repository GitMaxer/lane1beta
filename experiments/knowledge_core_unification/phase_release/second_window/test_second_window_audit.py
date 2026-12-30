"""Contract and actual raw regression tests. No owner imports."""
import copy, unittest
from second_window_audit import EOS, match_second, evaluate, native_path

D="a"*64; O="b"*64
def case(event=False):
    return {"key":"A","prompt":"Typed source query","upstream":D,"ca3":[1],
        "sources":[{"status":"QUALIFIED","trace":"unique","source":D,"direction":D}],
        "ids":[7]+([EOS] if event else []),"expected":[7,EOS],
        "finish":"learned_eos" if event else "no_mesh_event","ticks":10,
        "paths":[{"pos":0,"prefix":[],"event":True,"winner":7,"eos":-1.0,"eos_rank":2,"feature":D,"frames":[1,2,3,4],"recovery":0,"delivered":D,"encoded":D,"mixture":D},
                 {"pos":1,"prefix":[7],"event":event,"winner":EOS if event else None,"eos":1.0 if event else None,"eos_rank":1 if event else None,"feature":D,"frames":[5,6,7,8,9,10],"recovery":1,"delivered":D,"encoded":D,"mixture":D}]}
class AuditTest(unittest.TestCase):
    def test_equal_budget_event_vs_no_event(self):
        a,b=case(),case(True)
        self.assertEqual(match_second(a,b,O,O),"matched_aggregate_only")
        self.assertEqual(evaluate(a)["second"],"no_event")
        self.assertEqual(evaluate(b)["second"],"correct_eventful")
    def test_target_blind_matching(self):
        a,b=case(),case(True); del a["expected"]; b["expected"]=[7,8,EOS]
        self.assertEqual(match_second(a,b,O,O),"matched_aggregate_only")
        self.assertEqual(evaluate(b)["second"],"early_eos")
    def test_missing_event_cannot_emit_eos(self):
        a=case();a["paths"][1]["winner"]=EOS
        with self.assertRaises(ValueError):native_path(a)
        a=case();a["paths"][1]["score"]={"winner":EOS}
        with self.assertRaises(ValueError):native_path(a)
    def test_bad_frame_and_committed_prefix(self):
        a=case();a["paths"][1]["frames"]=[5,6,8,9]
        with self.assertRaises(ValueError):native_path(a)
        a=case();a["paths"][1]["prefix"]=[8]
        with self.assertRaises(ValueError):native_path(a)
    def test_more_windows_never_matched(self):
        a,b=case(),case(True);b["paths"][1]["recovery"]=2;b["paths"][1]["frames"] += [11,12]
        self.assertEqual(match_second(a,b,O,O),"aggregate_budget")
    def test_scope_and_first_mismatch(self):
        a,b=case(),case(True)
        self.assertEqual(match_second(a,b,O,D),"owner_or_case")
        b["sources"][0]["status"]="REVOKED"
        self.assertEqual(match_second(a,b,O,O),"source")
        b=case(True);b["paths"][0]["feature"]="c"*64
        self.assertEqual(match_second(a,b,O,O),"first_physical")
    def test_no_unknown_finish_or_fake_eos_margin(self):
        a=case(True);a["paths"][1]["eos_rank"]=2
        with self.assertRaises(ValueError):native_path(a)
        a=case(True);a["finish"]="bogus"
        with self.assertRaises(ValueError):native_path(a)
    def test_same_winner_not_same_trajectory(self):
        a,b=case(),case(True);b["paths"][0]["encoded"]="d"*64
        self.assertEqual(match_second(a,b,O,O),"first_physical")
        b=case(True);b["paths"][1]["encoded"]="d"*64
        self.assertEqual(match_second(a,b,O,O),"matched_aggregate_only")
if __name__=="__main__":unittest.main()
