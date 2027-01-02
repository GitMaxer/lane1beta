import unittest
from resilience_lab import *
class Tests(unittest.TestCase):
    def setUp(self):
        self.b=bind_hkb_read(core.read);self.w,self.q=fixture((("g0","g1","g2","g3"),)*3,2)
    def test_pins(self):self.assertEqual(pins(),9)
    def test_same_exact_labels_different_dependency_cut(self):
        expect={"shared":1,"disjoint":2,"overlap":3,"redundant":4}
        for mode,k in expect.items():
            r=diagnose(self.b,self.w,self.q,make_lineage(self.w,self.q,mode))
            self.assertEqual(r["label_minimum"],2);self.assertEqual(r["dependency_minimum"],k);self.assertTrue(r["verified"])
    def test_incomplete_even_when_label_deficit(self):
        w,q=fixture((("g0",),)*3,1);l=make_lineage(w,q,"shared")
        r=diagnose(self.b,w,q,l);self.assertEqual((r["label_minimum"],r["dependency_minimum"]),(0,0))
        r=diagnose(self.b,w,q,replace(l,rows=l.rows[:-1]));self.assertEqual(r["label_minimum"],0);self.assertIsNone(r["dependency_minimum"]);self.assertEqual(r["dependency_status"],"undefined")
    def test_stale_and_wrong_context(self):
        l=make_lineage(self.w,self.q,"shared");r=diagnose(self.b,self.w,self.q,replace(l,context="else"))
        self.assertIsNone(r["dependency_minimum"]);self.assertEqual(r["label_minimum"],2)
        w2=self.w.revise(retract=(self.w.facts[0].key,));r=diagnose(self.b,w2,self.q,l)
        self.assertIsNone(r["label_minimum"]);self.assertIsNone(r["dependency_minimum"])
    def test_exact_cap_and_one_under(self):
        l=make_lineage(self.w,self.q,"disjoint");a=diagnose(self.b,self.w,self.q,l)
        b=diagnose(self.b,self.w,self.q,l,a["total_work"]);self.assertEqual(b["dependency_minimum"],2)
        c=diagnose(self.b,self.w,self.q,l,a["total_work"]-1);self.assertEqual(c["dependency_status"],"deferred");self.assertIsNone(c["dependency_minimum"]);self.assertLessEqual(c["total_work"],a["total_work"]-1)
    def test_full_fixture_and_random_oracle(self):
        x=run();self.assertEqual(len([r for r in x["cases"]if r["verified"]]),36)
    def test_unknown_not_deficit(self):
        w,q=fixture((("g0",),(),("g1",)),1);r=diagnose(self.b,w,q,make_lineage(w,q,"disjoint"))
        self.assertIsNone(r["label_minimum"]);self.assertIsNone(r["dependency_minimum"])
if __name__=="__main__":unittest.main()
