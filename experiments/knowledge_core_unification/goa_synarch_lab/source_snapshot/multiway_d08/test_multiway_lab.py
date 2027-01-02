import unittest
from multiway_lab import *
class Tests(unittest.TestCase):
    def test_all_shapes_and_output_parity(self):
        for f in FAMILIES:
            for reg in REGIMES:
                s=fixture(random.Random(4),f,reg,5);expected=oracle(s)
                for purpose in ("count","all"):
                    q=Query(s.context,s.version,purpose)
                    methods=[("multiway","natural"),("multiway","reverse"),("multiway","degree"),("binary",None),("binary_semijoin",None)]
                    if purpose=="count":methods.append(("factor_count",None))
                    if purpose=="count"and f.startswith("path"):methods.append(("tree_count",None))
                    for m,o in methods:
                        r=run_method(s,q,f,m,10000000,o);self.assertEqual(r["count"],len(expected))
                        if purpose=="all":self.assertEqual(set(r["tuples"]),set(expected))
    def test_exact_cap_and_one_under(self):
        s=fixture(random.Random(6),"triangle","dense",6);q=Query(s.context,s.version,"all");a=run_method(s,q,"triangle","multiway",1000000,"degree")
        b=run_method(s,q,"triangle","multiway",a["work"],"degree");self.assertEqual(a["tuples"],b["tuples"])
        c=run_method(s,q,"triangle","multiway",a["work"]-1,"degree");self.assertEqual(c["status"],"deferred");self.assertIsNone(c["tuples"]);self.assertIsNone(c["count"])
    def test_scope_and_purpose(self):
        s=fixture(random.Random(6),"square","sparse",5)
        for q in (Query("wrong",s.version,"count"),Query(s.context,"old","count"),Query(s.context,s.version,"all")):
            r=run_method(s,q,"square","factor_count",1000000);self.assertEqual(r["status"],"refused")
    def test_malformed_scope_and_wrong_family(self):
        with self.assertRaises(ValueError):Scope("s",(3,3,3),((0,1,((0,0),(0,0))),))
        with self.assertRaises(ValueError):Scope("s",(3,3,3),((0,1,((4,0),)),))
        s=fixture(random.Random(2),"triangle","dense",4)
        self.assertEqual(run_method(s,Query(s.context,s.version,"count"),"path3","factor_count",1000000)["status"],"refused")
    def test_empty_observation_exact_zero(self):
        s=Scope("scope",(3,3,3),((0,1,()),(1,2,((0,0),))))
        for method,order in (("multiway","natural"),("binary",None),("binary_semijoin",None),("factor_count",None),("tree_count",None)):
            r=run_method(s,Query(s.context,s.version,"count"),"path3",method,1000000,order)
            self.assertEqual(r["count"],0);self.assertEqual(r["status"],"exact_finite_observed")
if __name__=="__main__":unittest.main()
