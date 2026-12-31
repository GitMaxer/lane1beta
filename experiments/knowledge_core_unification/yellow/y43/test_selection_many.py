import unittest,numpy as np
from selection import choose
from selection_many import choose_many
class Test(unittest.TestCase):
    def make(self,c):
        rng=np.random.default_rng(42);n=9*c;names=tuple(f"s-{i//9}-{i%9}"for i in range(n))
        S=rng.normal(size=(n,10));y=rng.integers(0,10,n);D=rng.normal(scale=.02,size=(n,n,10));ctx=[i//9 for i in range(n)]
        return names,S,y,D,ctx
    def test_exact_y35(self):
        a=self.make(4);self.assertEqual(choose(*a),choose_many(*a,(0,1),6))
    def test_multiphase_quota(self):
        for total,prior,quota in ((6,tuple(range(4)),3),(8,tuple(range(6)),2)):
            a=self.make(total);r=choose_many(*a,prior,quota)
            self.assertEqual(len(set(r["chosen"])),12)
            for c in prior:self.assertEqual(sum(int(s.split("-")[1])==c for s in r["chosen"]),quota)
            self.assertFalse(r["execution_permitted"])
    def test_missing_position_cannot_select(self):
        a=self.make(4);names=a[0];eligible=set(names)-{names[0],names[9],names[-1]}
        r=choose_many(*a,(0,1),6,eligible=eligible)
        self.assertTrue(set(r["chosen"])<=eligible)
        self.assertEqual(len(r["before"]),36)
    def test_bad_quota(self):
        with self.assertRaises(ValueError):choose_many(*self.make(4),(0,1),5)
if __name__=="__main__":unittest.main()
