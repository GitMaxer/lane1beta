import unittest
from dataclasses import replace
import numpy as np
from recurrent_neurogenesis import (GrowthPolicy,DemandLedger,GrowthBudget,
    Nomination,make_edit,install,assess,row_hash)


def graph(free=True):
    t=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]],np.int64)
    w=np.full((4,3),1/3,np.float32)
    if free:w[:,0]=0.;w[:,1:]=.5
    g=np.zeros_like(t)
    return t,w,g


class GrowthTests(unittest.TestCase):
    def test_signed_demand_and_bounded_ledger(self):
        p=replace(GrowthPolicy(),entries=2,source_top=1,credit_top=2)
        d=DemandLedger(4,p);pre=np.array([1.,0,0,0],np.float32)
        post=np.zeros(4,np.float32);c=np.array([0,1,-1,0],np.float32)
        d.observe(0,pre,post,c);d.observe(1,pre,post,c)
        a=d.rank(*graph())
        self.assertEqual(len(a),1);self.assertEqual((a[0].source,a[0].target,a[0].kind),(0,1,"birth"))
        d.observe(2,pre,post,-c);d.observe(3,pre,post,-c)
        self.assertFalse(d.rank(*graph()))
        d.observe(4,pre,post,np.array([0,0,1,1],np.float32))
        self.assertLessEqual(len(d.entries),2);self.assertGreater(d.evictions,0)
        with self.assertRaises(ValueError):d.observe(4,pre,post,c)

    def test_exact_birth_and_detached_rollback(self):
        t,w,g=graph();old=[x.copy() for x in (t,w,g)]
        n=Nomination(0,1,0,1,0,"birth",1.,2,1.,2)
        e=make_edit(t,w,g,n);install(t,w,g,e)
        self.assertEqual(g[0,0],1);self.assertEqual(np.count_nonzero(w[0]),3)
        self.assertAlmostEqual(float(w[0].sum()),1.)
        with self.assertRaises(ValueError):install(t,w,g,e)
        install(t,w,g,e,reverse=True)
        for a,b in zip((t,w,g),old):self.assertTrue(np.array_equal(a,b))

    def test_replacement_generation_and_stale_rollback(self):
        t,w,g=graph(False)
        t[0]=[0,2,3]
        n=Nomination(0,1,0,0,0,"replace",1.,3,1.,5)
        e=make_edit(t,w,g,n);old=w.copy()
        install(t,w,g,e)
        self.assertEqual(t[0,0],1)
        self.assertTrue(np.array_equal(w,old));self.assertEqual(g[0,0],1)
        with self.assertRaises(ValueError):make_edit(t,w,g,n)
        w[0,0]+=.01;w[0,1]-=.01
        with self.assertRaises(ValueError):install(t,w,g,e,reverse=True)

    def test_protect_duplicate_and_concentrated_row(self):
        t,w,g=graph(False)
        with self.assertRaises(ValueError):make_edit(t,w,g,Nomination(0,2,0,1,0,"replace",1,2,1,1))
        t[0]=[0,2,3];w[0]=[.8,.1,.1]
        with self.assertRaises(ValueError):make_edit(t,w,g,Nomination(0,1,0,0,0,"replace",1,2,1,1))

    def test_causal_future_order_harm_and_repeat(self):
        n=Nomination(0,1,0,0,0,"replace",1,2,1,3)
        self.assertTrue(assess(n,(4,5,6),(0,0,0),(.03,.02,.0)).accepted)
        self.assertEqual(assess(n,(4,5,6),(0,0,0),(.1,.1,-.03)).reason,"harm_veto")
        self.assertEqual(assess(n,(4,5,6),(0,0,0),(.1,0,0)).reason,"insufficient_repeated_gain")
        with self.assertRaises(ValueError):assess(n,(3,4),(0,0),(.1,.1))

    def test_probe_charges_both_arms_no_refund(self):
        p=replace(GrowthPolicy(),token_cap=40,max_probe_ticks=20,max_edits=1)
        b=GrowthBudget(p)
        for i in range(10):b.observe(i,.05)
        self.assertFalse(b.can_probe(8));self.assertFalse(b.can_edit())
        for i in range(10,20):b.observe(i,1.)
        self.assertTrue(b.can_probe(20));b.charge_probe(20)
        self.assertFalse(b.can_probe(1));b.charge_edit()
        self.assertFalse(b.can_edit());b.check()
        self.assertEqual(b.probe_ticks,20);self.assertEqual(b.edits,1)


if __name__=="__main__":unittest.main()
