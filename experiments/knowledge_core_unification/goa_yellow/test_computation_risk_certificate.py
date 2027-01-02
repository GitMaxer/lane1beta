"""Arithmetic fixtures, not HKB, physical or external statistical evidence."""
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import unittest
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from computation_risk_certificate import Case,Plan,Trial,assess,verify,_radius
finally:
    _sys.path.pop(0)


def digest(*x):
    return sha256(repr(x).encode()).hexdigest()


def panel(n, repeat=1, *, mode='good', policies=('p',)):
    cases=tuple(Case(f'owner{i}',f'q{j}',100) for i in range(n) for j in range(repeat))
    plan=Plan('fixture-only','same exact qualified objective','b',policies,cases,
              F(1,20),F(1,10),F(1,10),F(4,5),F(4,5),F(1,10))
    trials=[]
    for c in cases:
        for p in (*policies,'b'):
            s,w='qualified', (5,15) if p!='b' else (5,75)
            if p!='b' and mode=='unsafe' and c.group=='owner0': s='unsafe'
            if p!='b' and mode in ('miss','censor'): s,w='refused',(1,)
            if p=='b' and mode=='censor': s='refused'
            if p=='b' and mode=='exhaustive': s='exhaustive_no'
            trials.append(Trial(p,c.group,c.key,s,w,digest(p,c.group,c.key)))
    return plan,tuple(trials)


class TestRisk(unittest.TestCase):
    def test_group_not_row_count_and_grid(self):
        p,t=panel(2,1); q,u=panel(2,100)
        a,b=assess(p,t),assess(q,u)
        self.assertEqual(a.radius,b.radius)
        self.assertEqual(a.bounds[0].groups,b.bounds[0].groups)
        self.assertEqual(a.bounds[0].upper_unsafe_constraint,b.bounds[0].upper_unsafe_constraint)
        self.assertFalse(a.bounds[0].arithmetic_pass)
        p,t=panel(2,1,policies=('p','q','r','s'))
        self.assertGreater(assess(p,t).radius,a.radius)
        self.assertEqual(assess(p,t).simultaneous_tests,20)

    def test_conditional_math_pass_no_authority(self):
        p,t=panel(1000)
        c=assess(p,t)
        self.assertTrue(c.bounds[0].arithmetic_pass)
        self.assertFalse(c.admitted_policies)
        self.assertFalse(c.execution_permitted)
        # Trust-boundary callbacks explicitly synthetic only to test plumbing.
        opts=dict(check_design=lambda _: True,check_evidence=lambda _,t: True)
        c=assess(p,t,**opts)
        self.assertEqual(c.admitted_policies,('p',))
        self.assertFalse(c.execution_permitted)
        self.assertTrue(verify(c,p,t,**opts))
        self.assertFalse(verify(replace(c,execution_permitted=True),p,t,**opts))
        self.assertFalse(verify(c,p,t))
        self.assertFalse(assess(p,t,check_design=lambda _: False,
                                check_evidence=lambda _,t: True).admitted_policies)
        self.assertFalse(assess(p,t,check_design=lambda _: True,
                                check_evidence=lambda _,t: t.key!='q0').admitted_policies)

    def test_two_distinct_errors_and_censor(self):
        p,t=panel(1000,mode='unsafe')
        c=assess(p,t).bounds[0]
        self.assertEqual((c.unsafe,c.missed_verified),(1,1))
        self.assertFalse(c.arithmetic_pass)
        p,t=panel(1000,mode='miss')
        c=assess(p,t).bounds[0]
        self.assertEqual((c.unsafe,c.missed_verified,c.abstained),(0,1000,1000))
        self.assertGreater(c.upper_miss_constraint,0)
        self.assertFalse(c.arithmetic_pass)
        p,t=panel(1000,mode='censor')
        c=assess(p,t).bounds[0]
        self.assertEqual((c.verified_opportunities,c.censored_opportunities),(0,1000))
        self.assertGreater(c.upper_miss_constraint,0)
        self.assertEqual(c.lower_verified_opportunity,0)
        self.assertFalse(c.arithmetic_pass)

    def test_inventory_and_work(self):
        p,t=panel(2)
        for malformed in (t[:-1],t+(t[0],),
            (replace(t[0],work=(100,1)),)+t[1:],
            (replace(t[0],work=(True,)),)+t[1:],
            (replace(t[0],receipt=t[1].receipt),)+t[1:],
            (replace(t[0],group='foreign'),)+t[1:],
            (replace(t[0],work=(-1,)),)+t[1:],
            (replace(t[0],status='maybe'),)+t[1:]):
            with self.assertRaises(ValueError): assess(p,malformed)
        with self.assertRaises(ValueError): assess(replace(p,policies=('p','p')),t)
        with self.assertRaises(ValueError): assess(replace(p,min_coverage=F(0)),t)
        with self.assertRaises(ValueError): assess(p,(t[0],replace(t[1],status='unsafe'))+t[2:])

    def test_exact_upward_radius(self):
        # mathematical upper bound on ln(100)/(2*1000); 0.049 well below dyadic bound
        self.assertGreaterEqual(_radius(1000,5,F(1,20)),F(49,1000))
        self.assertGreater(_radius(1,5,F(1,20)),1)


if __name__=='__main__': unittest.main()
