"""Arithmetic fixtures only; neither calibrated owner data nor HKB/native."""
import unittest
from fractions import Fraction as F
from dataclasses import replace
from math import comb
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from test_computation_risk_certificate import panel
    from group_event_risk_certificate import (upper_cp,min_zero_failure_groups,
        assess_group_events,verify_group_events)
finally:
    _sys.path.pop(0)


class TestGroupEvent(unittest.TestCase):
    def test_exact_grid_and_boundaries_independent_oracle(self):
        for n in range(1,11):
            for k in range(n):
                alpha=F(1,37)
                u=upper_cp(n,k,alpha,scale=1000)
                def tail(p):
                    return sum((comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1)),F(0))
                self.assertLessEqual(tail(u),alpha)
                self.assertGreater(tail(u-F(1,1000)),alpha)
        self.assertEqual(upper_cp(0,0,F(1,20)),1)
        self.assertEqual(upper_cp(5,5,F(1,20)),1)
        self.assertEqual(upper_cp(1,0,F(1,20)),F(19,20))
        self.assertEqual(min_zero_failure_groups(F(1,20),F(1,900)),133)
        self.assertEqual(min_zero_failure_groups(F(1,10),F(1,900)),65)
        with self.assertRaises(ValueError): upper_cp(2,3,F(1,20))
        with self.assertRaises(ValueError): upper_cp(True,0,F(1,20))

    def test_group_event_and_actual_eligible_denominators(self):
        p,t=panel(3,repeat=4)
        # One accepted group with 1 unsafe; one fully refused with verified
        # opportunities; one fully censored comparator, candidate refused.
        rows=[]
        for r in t:
            if r.group=='owner0' and r.policy=='p' and r.key=='q0':
                r=replace(r,status='unsafe')
            if r.group in ('owner1','owner2') and r.policy=='p':
                r=replace(r,status='refused')
            if r.group=='owner2' and r.policy=='b':
                r=replace(r,status='refused')
            rows.append(r)
        cert=assess_group_events(p,tuple(rows)); b=cert.bounds[0]
        self.assertEqual((b.groups,b.accepted_groups,b.unsafe_groups),(3,1,1))
        self.assertEqual((b.opportunity_groups,b.missed_groups,b.censored_groups,
                          b.censored_without_verified_opportunity_groups),(2,2,1,1))
        self.assertEqual(b.upper_unsafe_given_accepted_group,1)
        self.assertEqual(b.upper_miss_given_opportunity_group,1)
        self.assertFalse(b.arithmetic_pass)

    def test_duplication_and_unseen_group_risk(self):
        p,t=panel(1,repeat=1);q,u=panel(1,repeat=150)
        a,b=assess_group_events(p,t),assess_group_events(q,u)
        self.assertEqual(a.bounds[0].upper_unsafe_given_accepted_group,b.bounds[0].upper_unsafe_given_accepted_group)
        self.assertEqual(a.bounds[0].upper_miss_given_opportunity_group,b.bounds[0].upper_miss_given_opportunity_group)
        self.assertEqual(b.bounds[0].accepted_groups,1)
        self.assertFalse(b.admitted_policies)

    def test_distinct_plan_and_external_callbacks(self):
        from computation_risk_certificate import plan_digest
        p,t=panel(1000)
        c=assess_group_events(p,t)
        self.assertTrue(c.bounds[0].arithmetic_pass)
        self.assertFalse(c.admitted_policies)
        self.assertNotEqual(c.plan_digest,plan_digest(p))
        expect=c.plan_digest
        opts=dict(check_iid_design=lambda d: d==expect,check_evidence=lambda d,t: d==expect)
        c=assess_group_events(p,t,**opts)
        self.assertEqual(c.admitted_policies,('p',))
        self.assertFalse(c.execution_permitted)
        self.assertTrue(verify_group_events(c,p,t,**opts))
        self.assertFalse(verify_group_events(replace(c,execution_permitted=True),p,t,**opts))
        self.assertFalse(verify_group_events(c,p,t))
        self.assertFalse(assess_group_events(p,t,check_iid_design=lambda d:d==plan_digest(p),
                                       check_evidence=lambda d,t:True).admitted_policies)

    def test_zero_eligible_or_no_safe_opportunity(self):
        p,t=panel(100,mode='censor')
        c=assess_group_events(p,t).bounds[0]
        self.assertEqual((c.accepted_groups,c.opportunity_groups,c.censored_groups),(0,0,100))
        self.assertEqual(c.upper_unsafe_given_accepted_group,1)
        self.assertEqual(c.upper_miss_given_opportunity_group,1)
        self.assertFalse(c.arithmetic_pass)


if __name__=='__main__': unittest.main()
