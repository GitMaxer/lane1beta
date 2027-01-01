import dataclasses,math,unittest,numpy as np
from foundation import *

class Foundation(unittest.TestCase):
    def setUp(self):
        self.c=case(991,0)
        self.o=observe(self.c,self.c.initial,())
        self.a=self.o.candidates[0]
        self.b=Budget(2,(.9,.9),0.)
        d=feature(self.o,self.a).size
        self.v=Value((np.zeros(d),np.zeros(d)),frozenset({1,2}))
        self.r=Risk(self.v,{(0,i,bucket(self.o)):0.4 for i in range(len(OPS))},frozenset({3,4}))
    def test_budget_and_authority(self):
        a=dataclasses.replace(self.a,authorized=True,zone=0)
        self.assertTrue(self.b.admitted(a,()))
        self.assertFalse(self.b.admitted(dataclasses.replace(a,authorized=False),()))
        self.assertFalse(self.b.admitted(a,(a.address,)))
        self.assertFalse(Budget(1,(.1,.9),0.).admitted(a,()))
        self.assertFalse(Budget(0,(.9,.9),0.).admitted(a,()))
        with self.assertRaises(ValueError):self.b.spend(a,(a.address,))
        self.assertAlmostEqual(self.b.spend(a,()).energy[0],.72)
    def test_chemistry_is_not_estimated_truth(self):
        r=Risk(self.v,{(0,i,bucket(self.o)):0.015 for i in range(len(OPS))},frozenset({3,4}))
        score=r.lower(self.o,self.a)
        self.assertIsNotNone(choose(r,self.o,self.b))
        self.assertIsNone(choose(r,self.o,Budget(2,(.9,.9),1.)))
        self.assertEqual(score,r.lower(self.o,self.a))
        self.assertIsNone(choose(self.r,self.o,Budget(0,(.9,.9),0.)))
        self.assertIsNotNone(choose(self.r,self.o,self.b))
    def test_target_absent_from_observation(self):
        c=dataclasses.replace(self.c,target=((self.c.target[0]+1)%NCLASS,(self.c.target[1]+1)%NCLASS))
        o2=observe(c,self.c.initial,())
        self.assertEqual(self.o,o2)
        self.assertEqual(choose(self.r,self.o,self.b),choose(self.r,o2,self.b))
    def test_absence_calibration_stops(self):
        r=Risk(self.v,{},frozenset({3,4}))
        self.assertIsNone(choose(r,self.o,self.b))
        self.assertIsNotNone(choose(r,self.o,self.b,fixed=True))
    def test_no_authorized_candidate_stops(self):
        o=dataclasses.replace(self.o,candidates=tuple(dataclasses.replace(a,authorized=False) for a in self.o.candidates))
        self.assertIsNone(choose(self.r,o,self.b))
        self.assertIsNone(choose(self.r,o,self.b,fixed=True))
    def test_source_leak(self):
        with self.assertRaises(ValueError):distinct({1,2},{2,3})
        with self.assertRaises(ValueError):evaluate(self.r,[case(1,0)],'single')
    def test_duplicate_receipt_rejected(self):
        rows=receipts([case(500,0)])
        self.assertTrue(rows)
        with self.assertRaises(ValueError):fit(rows+[rows[0]])
    def test_no_quota_filler(self):
        r=Risk(self.v,{},frozenset({3,4}))
        a=evaluate(r,[case(500,i) for i in range(10)],'adaptive',cap=10)
        self.assertEqual(stats(a)['extra'],0)
    def test_cost_matched_fixed_and_eligibility(self):
        cases=[case(500,i) for i in range(20)]
        a=evaluate(self.r,cases,'adaptive',cap=20);k=stats(a)['extra']
        f=evaluate(self.r,cases,'matched_fixed',cap=k)
        self.assertEqual(stats(f)['extra'],k)
        for c,row in zip(cases,a,strict=True):
            used=();b=c.budget
            for addr in row['chosen']:
                a=c.candidates[addr]
                self.assertTrue(b.admitted(a,used))
                b=b.spend(a,used);used=used+(addr,)
    def test_immutable_calibration(self):
        with self.assertRaises(TypeError):self.r.corrections[(0,1,1)]=999
    def test_physical_schema_not_synthetic(self):
        with self.assertRaises(ValueError):self.v.prediction({"schema":"blue.predecode.physical.v1"},self.a)
    def test_receipt_content_bounds(self):
        rows=receipts([case(500,0)])
        with self.assertRaises(ValueError):dataclasses.replace(rows[0],after=100).validate()
    def test_stop_not_rewarded_by_coverage(self):
        o=self.o
        r=Risk(self.v,{(0,i,bucket(o)):-.1 for i in range(len(OPS))},frozenset({3,4}))
        self.assertIsNone(choose(r,o,self.b))
if __name__=='__main__':unittest.main()
