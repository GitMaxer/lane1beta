import unittest
from dataclasses import replace
import numpy as np
from .zone_activation import *

class TestZAP(unittest.TestCase):
    def setUp(self):
        self.h=np.arange(64,dtype=np.float32); self.h[0]=-0.
        self.top=Topology('geom-C',(1,2,3),((0,1,1),(1,2,2)))
        self.p=(Hypothesis('local-0',(0,)),Hypothesis('local-1',(1,)),Hypothesis('local-2',(2,)),Hypothesis('binding-01',(0,1),((0,1),)),Hypothesis('binding-12',(1,2),((1,2),)))
        self.ev=Evidence('held-1','context-A',self.top.identity,fingerprint(self.h),4,(2.,0.,-2.),(.25,-1.),'unique')
        self.cal=Temperature('context-A',1.,tuple('cal-'+str(i) for i in range(8)),.3)
    def go(self,**changes):
        args=dict(h=self.h,topology=self.top,hypotheses=self.p,evidence=self.ev,chemistry=Chemistry(1.,0.),calibration=self.cal,expected_source='held-1',expected_context='context-A',expected_generation=4,budget=self.top.full_cost)
        args.update(changes); return route(**args)
    def test_exact_h_and_structured_support(self):
        rng=np.random.default_rng(42)
        for dtype in (np.float32,np.float64):
            for shape in ((64,),(8,8)):
                for _ in range(50):
                    h=rng.normal(size=shape).astype(dtype); h.flat[0]=-0.
                    if h.ndim==2: h=h[:,::-1]  # logical C-order, strided input
                    before=h.tobytes(); h.flags.writeable=False
                    ev=replace(self.ev,h_sha=fingerprint(h))
                    for chem in (Chemistry(1,0),Chemistry(.5,0),Chemistry(.1,0),Chemistry(.8,.4)):
                        d=self.go(h=h,evidence=ev,chemistry=chem)
                        self.assertEqual(h.tobytes(),before); self.assertEqual(d.knowledge_sha,fingerprint(h))
                        for alt in d.alternatives:
                            p=next(p for p in self.p if p.identity==alt.identity)
                            self.assertEqual(alt.zones,p.zones)
                            self.assertEqual(alt.edges,p.edges)
                            self.assertEqual(tuple(np.flatnonzero(alt.zone_weight)),p.zones)
                            self.assertEqual(tuple(self.top.edges[i] for i in np.flatnonzero(alt.edge_weight)),p.edges)
                            self.assertAlmostEqual(sum(alt.zone_weight)+sum(alt.edge_weight),1.)
                            self.assertLessEqual(alt.cost,d.budget)
    def test_chemistry_affects_relative_weights_not_h(self):
        stock=self.go(); adaptive=self.go(chemistry=Chemistry(.7,.1))
        self.assertEqual(stock.status,'selected'); self.assertEqual(stock.chosen.identity,'local-0')
        self.assertNotEqual(stock.temperature,adaptive.temperature)
        self.assertNotEqual(stock.alternatives,adaptive.alternatives)
        # Global additive shift cancels; no false routing-change claim.
        shift=self.go(evidence=replace(self.ev,zone=tuple(x+3 for x in self.ev.zone),edge=tuple(x+3 for x in self.ev.edge)))
        self.assertEqual(stock.chosen.identity,shift.chosen.identity)
        np.testing.assert_allclose([a.probability for a in stock.alternatives],[a.probability for a in shift.alternatives],rtol=0,atol=1e-14)
    def test_all_budget_arms_exact_and_permutation(self):
        for b in range(self.top.full_cost+1):
            for chemistry in (Chemistry(1,0),Chemistry(.5,0),Chemistry(.7,.4),Chemistry(.1,.1)):
                a=self.go(budget=b,chemistry=chemistry)
                self.assertEqual(a,self.go(budget=b,chemistry=chemistry,hypotheses=self.p[::-1]))
                costs={p.identity:sum(self.top.zone_cost[z] for z in p.zones)+sum(c for x,y,c in self.top.edge_cost if (x,y) in p.edges) for p in self.p}
                feasible={i for i,c in costs.items() if c<=a.budget}
                self.assertEqual({p.identity for p in a.alternatives},feasible if len(feasible)>=2 else set())
                if a.chosen is not None: self.assertLessEqual(a.chosen.cost,a.budget)
    def test_fail_closed(self):
        for ev in (replace(self.ev,status='unknown'),replace(self.ev,status='ambiguous'),replace(self.ev,status='stale'),replace(self.ev,source='wrong'),replace(self.ev,context='wrong'),replace(self.ev,geometry='wrong'),replace(self.ev,generation=3),replace(self.ev,h_sha='0'*64)):
            self.assertIsNone(self.go(evidence=ev).chosen)
        self.assertEqual(self.go(chemistry=Chemistry(.1,0)).status,'deferred')
        self.assertIsNone(self.go(calibration=replace(self.cal,calibration_sources=('held-1',)+self.cal.calibration_sources[1:])).chosen)
        self.assertEqual(self.go(evidence=replace(self.ev,zone=(0,0,0),edge=(0,0)),cost_penalty=0,min_probability=0,min_margin=0).status,'abstain')
        with self.assertRaises(ValueError): self.go(hypotheses=self.p+(Hypothesis('bad',(0,2),((0,2),)),))
        with self.assertRaises(ValueError): self.go(hypotheses=(self.p[0],replace(self.p[0],identity='duplicate')))
        with self.assertRaises(ValueError): self.go(evidence=replace(self.ev,zone=(1,np.nan,0)))
    def test_temperature_fit(self):
        rows=tuple(CalibrationRow('cal-'+str(i),'context-A',(4.,0.),0 if i%2 else 1) for i in range(20))
        c=fit_temperature(rows,'context-A')
        self.assertGreater(c.value,1.)
        self.assertAlmostEqual(c.nll, float(np.logaddexp(4/c.value,0)-2/c.value))
        with self.assertRaises(ValueError): fit_temperature(rows,'context-A',fit_sources=('cal-0',))
        with self.assertRaises(ValueError): fit_temperature(rows[:-1]+(rows[0],),'context-A')
        with self.assertRaises(ValueError): fit_temperature(rows,'context-B')
        # Direct independent held check, not used to fit temperature.
        held=np.array([0,1]*50); logits=np.tile([4.,0.],(len(held),1));
        def nll(t): return float(np.mean(np.logaddexp(logits[:,0]/t,logits[:,1]/t)-logits[np.arange(len(held)),held]/t))
        self.assertLess(nll(c.value),nll(1.))
    def test_adversarial_ambiguous_never_promoted_by_dominant_candidate(self):
        dominant=replace(self.ev,zone=(1000.,-1000.,-1000.),edge=(-1000.,-1000.))
        for status in ('unknown','qualified','ambiguous','stale','deferred'):
            for b in range(self.top.full_cost+1):
                for chem in (Chemistry(1,0),Chemistry(.5,0),Chemistry(.1,0)):
                    d=self.go(evidence=replace(dominant,status=status),budget=b,chemistry=chem,min_probability=0,min_margin=0)
                    self.assertIsNone(d.chosen); self.assertEqual(d.alternatives,()); self.assertTrue(d.reason.startswith('upstream_'))
        self.assertEqual(self.go(evidence=dominant).status,'selected')
    def test_extreme_scores_preserve_declared_support_and_finite_weights(self):
        d=self.go(evidence=replace(self.ev,zone=(1000,-1000,0),edge=(-1000,1000)),calibration=replace(self.cal,value=.125),chemistry=Chemistry(.25,0),min_probability=0,min_margin=0)
        for a in d.alternatives:
            self.assertTrue(np.isfinite(a.zone_weight+a.edge_weight).all())
            self.assertAlmostEqual(sum(a.zone_weight)+sum(a.edge_weight),1.)
            p=next(x for x in self.p if x.identity==a.identity)
            self.assertEqual((a.zones,a.edges),(p.zones,p.edges))
    def test_infeasible_alternative_deferred_not_false_certainty(self):
        a=self.go(budget=1); self.assertEqual(a.status,'deferred'); self.assertEqual(a.reason,'insufficient_feasible_alternatives')

if __name__=='__main__': unittest.main()
