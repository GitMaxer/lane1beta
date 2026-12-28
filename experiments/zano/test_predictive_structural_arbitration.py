import unittest
from fractions import Fraction
from math import comb,prod
import numpy as np
from predictive_structural_arbitration import (ArbitrationPolicy,SelfStateHistory,
    WaitingPairs,tail_probability,priority)
from recurrent_neurogenesis import Nomination


def nom(t,score=.5):
    return Nomination(0,t,0,0,0,"birth",score,2,1.,10)


class PredictiveTests(unittest.TestCase):
    def test_tail_exact_probability_and_monotonicity(self):
        for a,b in [(1,3),(3,5),(12,16),(1,67)]:
            for n in range(17):
                expected=sum(Fraction(comb(n,k)*prod(range(a,a+k))*prod(range(b,b+n-k)),prod(range(a+b,a+b+n))) for k in range(2,n+1))
                self.assertAlmostEqual(tail_probability(a,b,n,2),float(expected),places=13)
                if n:self.assertGreaterEqual(tail_probability(a,b,n,2),tail_probability(a,b,n-1,2))
        self.assertEqual(tail_probability(1,3,4,0),1.)
        with self.assertRaises(ValueError):tail_probability(0,3,4,2)

    def test_joint_bitsets_and_bounded_history(self):
        h=SelfStateHistory(17,ArbitrationPolicy(history=8))
        for i in range(12):
            pre=np.zeros(17,np.float32);credit=pre.copy()
            pre[9]=.5 if i%2==0 else .01
            credit[16]=1. if i%3==0 else -1.
            h.observe(i,pre,credit,.08,4+i%2,3+i%2)
        p=h.contact(9,16,4,16,2,40,160,4,1200)
        self.assertEqual((p.history,p.cutoff,p.hits),(8,11,1))
        self.assertEqual(p.p_next,2/12);self.assertEqual(h.payload_bytes,8*(6+10))
        self.assertTrue(4<=p.expected_span<=16)
        self.assertAlmostEqual(p.nominal_ticks,2*3.5*p.expected_span)
        self.assertEqual(h.state().minted,4.5)
        self.assertEqual(h.state().suffix_ticks,3.5)
        with self.assertRaises(ValueError):h.observe(11,pre,credit,.08,4,3)

    def test_float32_threshold_matches_coverage_float_semantics(self):
        h=SelfStateHistory(8);pre=np.zeros(8,np.float32);credit=pre.copy();credit[1]=1.
        pre[0]=np.float32(.08)
        h.observe(1,pre,credit,.08,4,3)
        pre[0]=np.nextafter(pre[0],np.float32(np.inf));h.observe(2,pre,credit,.08,4,3)
        self.assertEqual(h.contact(0,1,4,16,2,40,160,4,1200).hits,1)

    def test_forecast_does_not_consume_tokens_or_mask_budget(self):
        h=SelfStateHistory(8)
        x=np.ones(8,np.float32)
        h.observe(1,x,x,.08,0,16)
        p=h.contact(0,1,4,16,2,1,160,4,0)
        self.assertFalse(p.affordable);self.assertLess(p.headroom,0)
        self.assertEqual(p.remaining_probe_ticks,0)
        self.assertEqual(len(h.rows),1)

    def test_fair_turn_overrides_soft_priority_without_resurrecting_invalid(self):
        a,b=nom(1),nom(2)
        w=WaitingPairs(ArbitrationPolicy(wait_limit=2));h=SelfStateHistory(8)
        p=h.contact(0,1,4,16,2,0,160,4,0)
        q=h.contact(0,2,4,16,2,160,160,4,1200)
        w.settle((a,b),b);w.settle((a,b),b)
        self.assertGreater(priority(a,p,(),w.age(a)),priority(b,q,(),w.age(b)))
        w.settle((b,),b);self.assertEqual(w.age(a),0)
