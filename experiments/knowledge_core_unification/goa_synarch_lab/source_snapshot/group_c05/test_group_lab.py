import itertools, unittest
import numpy as np
from group_lab import *

class Tests(unittest.TestCase):
    def test_exact_against_literal_subsets(self):
        rng=np.random.default_rng(42)
        for k in ("dense","sparse","biased"):
            a,_,_=generate(rng,9,k)
            for mode in MODES:
                best=();bm=0
                for n in range(1,len(a)+1):
                    for g in itertools.combinations(range(len(a)),n):
                        ps=list(itertools.combinations(g,2))
                        if any(a[i,j]==N for i,j in ps):continue
                        miss=sum(a[i,j]==U for i,j in ps);deg=max(sum(a[i,j]==U for j in g if j!=i) for i in g)
                        if feasible(mode,n,miss,deg) and objective(g,miss)>objective(best,bm):best,bm=g,miss
                r=solver(a,mode,10**6)
                self.assertEqual((r["group"],r["unknown"]),(best,bm))
                self.assertTrue(r["complete"])
    def test_quasi_nonhereditary(self):
        a=np.ones((5,5),np.int8);a[0,1]=a[1,0]=U
        self.assertFalse(feasible("quasi80",2,1,1))
        self.assertEqual(solver(a,"quasi80",1000)["group"],tuple(range(5)))
        self.assertEqual(solver(a,"clique",1000)["unknown"],0)
    def test_contradiction_never_included(self):
        a=np.ones((5,5),np.int8);a[0,1]=a[1,0]=N
        for mode in MODES:
            r=solver(a,mode,1000);self.assertFalse({0,1}.issubset(r["group"]))
    def test_strict_proof_and_cap(self):
        a=np.ones((10,10),np.int8)
        r=solver(a,"clique",2);self.assertFalse(r["complete"]);self.assertEqual(r["status"],"observed_pairwise")
        r=solver(a,"clique",1000);self.assertTrue(r["complete"]);self.assertEqual(len(r["group"]),10)
    def test_unknown_not_certified(self):
        a=np.ones((5,5),np.int8);a[0,1]=a[1,0]=U
        for mode in ("plex2","quasi80"):
            self.assertEqual(solver(a,mode,1000)["status"],"hypothetical")
    def test_shift_observation_and_marginals(self):
        for kind in ("dense","partial","sparse","biased"):
            a,t,s=generate(np.random.default_rng(123),18,kind)
            m=a!=U;self.assertTrue(np.array_equal(t[m],s[m]))
            self.assertEqual(int(t.sum()),int(s.sum()))
            for mode in MODES:
                r=solver(a,mode,96);self.assertEqual(scores(a,t,r)["false_certificate"],0);self.assertEqual(scores(a,s,r)["false_certificate"],0)
    def test_budgets_and_selection(self):
        rng=np.random.default_rng(4);fit=calibrate(rng,12,2);a,t,_=generate(rng,12,"partial");s=select(a,fit)
        self.assertIn(s,MODES)
        for m in MODES:
            for method in ("exact","greedy"):
                r=solver(a,m,24,method)
                self.assertLessEqual(r["states"],24)
                self.assertEqual(scores(a,t,r)["false_certificate"],0)
    def test_cached_greedy_parity_and_pair_cap(self):
        for kind in ("dense","partial","sparse","biased"):
            a,_,_=generate(np.random.default_rng(77),18,kind)
            for mode in MODES:
                r=solver(a,mode,96,"greedy");z=solver(a,mode,96,"greedy_cached")
                for k in ("group","unknown","states","complete","status"):self.assertEqual(r[k],z[k])
                for method in ("exact","greedy_cached"):
                    q=solver(a,mode,384,method,384)
                    self.assertLessEqual(q["pairs"],384)
                    self.assertLessEqual(q["states"],384)
    def test_receipt_authority_boundaries(self):
        a=np.ones((5,5),np.int8);a[0,1]=a[1,0]=U
        r=solver(a,"quasi80",1000);receipt=make_receipt(a,r,"role:A")
        self.assertTrue(verify_receipt(a,receipt,"role:A"))
        self.assertFalse(verify_receipt(a,{**receipt,"status":"observed_pairwise"},"role:A"))
        self.assertFalse(verify_receipt(a,receipt,"role:B"))
        self.assertFalse(verify_receipt(a,{**receipt,"unknown":[]},"role:A"))
        a2=a.copy();a2[0,1]=a2[1,0]=N
        self.assertFalse(verify_receipt(a2,receipt,"role:A"))
    def test_plex_and_quasi_answer_different_questions(self):
        # two unknown edges share a vertex; quasi permits 2/10 missing, plex2 does not.
        a=np.ones((5,5),np.int8);a[0,1]=a[1,0]=a[0,2]=a[2,0]=U
        self.assertEqual(len(solver(a,"quasi80",1000)["group"]),5)
        self.assertLess(len(solver(a,"plex2",1000)["group"]),5)

if __name__=="__main__":unittest.main()
