import unittest
from dataclasses import replace
import numpy as np
from paired_utility import *

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=[case(102,i,'held') for i in range(32)]
        cls.model=fit(list(training([case(100,i,'fit') for i in range(24)])))
    def test_pair_identity_and_budget(self):
        c=self.cases[0]; r=receipt(c,c[7],())
        r.validate(); name,tag,o=r.candidates[0]
        with self.assertRaises(ValueError):replace(r,candidates=((name,tag+'wrong',o),)+r.candidates[1:]).validate()
        with self.assertRaises(ValueError):replace(r,candidates=((name,tag,replace(o,work=o.work+1)),)+r.candidates[1:]).validate()
        with self.assertRaises(ValueError):replace(r,candidates=r.candidates[:-1]).validate()
    def test_duplicate_and_source_leakage(self):
        fit_rows=list(training([case(100,i,'fit') for i in range(4)]))
        with self.assertRaises(ValueError):fit(fit_rows+[fit_rows[0]])
        with self.assertRaises(ValueError):evaluate(self.model,[case(100,999,'held')],'fixed')
    def test_equal_budgets(self):
        for a in ('adaptive','fixed','sham','reread'):
            rows=evaluate(self.model,self.cases,a)
            self.assertEqual(sum(r['cost'] for r in rows),64)
            self.assertEqual(sum(r['ticks'] for r in rows),64)
    def test_eos_and_prefix(self):
        a=Outcome((1,2),True,(1,2),2,2)
        b=replace(a,eos=False)
        c=replace(a,tokens=(1,3))
        d=replace(a,tokens=())
        self.assertTrue(a.complete);self.assertEqual(a.quality,1.25)
        self.assertEqual(b.quality,.25)
        self.assertEqual(c.quality,.125)
        self.assertEqual(d.quality,0)
    def test_prediction_inference_target_free(self):
        c=self.cases[0];x=observed(c,c[7],())
        c2=c[:4]+((5,5),)+c[5:]
        np.testing.assert_array_equal(x,observed(c2,c[7],()))
        self.assertEqual(self.model.choose(x,1),self.model.choose(observed(c2,c[7],()),1))
    def test_tied_arms_refuse(self):
        m=Learned((np.zeros((2,len(ACTS))),)*2,frozenset(),2)
        a,p,qualified=m.choose([1,0],1)
        self.assertEqual(a,0);self.assertFalse(qualified)
    def test_cal_source_gate(self):
        with self.assertRaises(ValueError):calibrate(self.model,[self.cases,self.cases])
        with self.assertRaises(ValueError):calibrate(self.model,[self.cases,[case(100,0,'cal')]])
    def test_nonfinite_or_alias_model_and_budget_rejected(self):
        o=Outcome((1,2),True,(1,2),1,1)
        for kwargs in ({'ticks':float('nan')},{'work':True},{'eos':'truthy'},{'tokens':(True,2)}):
            with self.assertRaises(ValueError):replace(o,**kwargs).validate()
        with self.assertRaises(ValueError):self.model.choose(observed(self.cases[0],self.cases[0][7],()),1,margin=float('nan'))
        w=np.zeros((2,len(ACTS)));m=Learned((w,w),frozenset(),2);w[0,0]=99.
        self.assertEqual(m.weights[0][0,0],0.)
        with self.assertRaises(ValueError):m.weights[0].setflags(write=True)
    def test_mixed_cal_groups_refuse(self):
        g1=[case(102,0,'cal'),case(103,0,'cal')];g2=[case(103,1,'cal')]
        with self.assertRaises(ValueError):calibrate(self.model,[g1,g2])
    def test_no_hidden_cost_adjust(self):
        r=evaluate(self.model,self.cases,'adaptive')
        for q in r:self.assertAlmostEqual(q['net'],q['quality']-COST*(q['cost']-1))
if __name__=='__main__':unittest.main()

