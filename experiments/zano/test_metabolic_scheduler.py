import unittest
from dual_time import Epoch
from metabolic_scheduler import ComputePolicy,Observation,ProbeScheduler,next_gap

class SchedulerTests(unittest.TestCase):
    def test_chemistry_changes_cadence(self):
        p=ComputePolicy()
        self.assertLess(next_gap(p,Observation(.525,1.,1.,.04)),
                        next_gap(p,Observation(.92,.2,1.,.04)))
        self.assertLess(next_gap(p,Observation(.92,1.,1.,.04)),
                        next_gap(p,Observation(.92,.1,1.,.04)))
        self.assertLess(next_gap(p,Observation(.525,.5,.5,.04)),
                        next_gap(p,Observation(.92,.5,.5,.04)))

    def test_residual_not_authorization(self):
        p=ComputePolicy()
        s=ProbeScheduler(p,Epoch(0,128))
        obs=Observation(.92,1.,1.,0.)
        for t in range(128):
            if s.should_probe(t): s.record(t,False,obs)
        self.assertFalse(s.admitted)
        self.assertEqual(s.count,p.max_checks)
        self.assertGreater(s.refusals["budget_exhausted"],0)

    def test_periodic(self):
        p=ComputePolicy(mode="periodic",periodic_gap=5,max_checks=3)
        s=ProbeScheduler(p,Epoch(8,40))
        for t in range(8,40):
            if s.should_probe(t): s.record(t,False,Observation(.7,.5,.4,.01))
        self.assertEqual(s.probes,[8,13,18])

    def test_exact_witness_only(self):
        p=ComputePolicy()
        s=ProbeScheduler(p,Epoch(0,64))
        self.assertTrue(s.should_probe(0))
        s.record(0,False,Observation(.7,1.,1.,.1))
        for t in range(1,64):
            if s.should_probe(t):
                s.record(t,True)
                break
        self.assertTrue(s.admitted)
        self.assertEqual(s.count,2)
        with self.assertRaises(ValueError):s.should_probe(t+1)

    def test_boundary_reset(self):
        p=ComputePolicy(max_checks=1)
        for start in [0,64]:
            s=ProbeScheduler(p,Epoch(start,start+64))
            self.assertTrue(s.should_probe(start))
            s.record(start,False,Observation(.7,.5,.1,.2))
            self.assertFalse(s.should_probe(start+1))

    def test_economic_guard(self):
        s=ProbeScheduler(ComputePolicy(setup_cost=128),Epoch(0,64))
        for t in range(64): self.assertFalse(s.should_probe(t))
        self.assertEqual(s.count,0)
        self.assertEqual(s.refusals["insufficient_horizon_or_cost"],64)

    def test_no_late_probe(self):
        s=ProbeScheduler(ComputePolicy(max_checks=100,min_remaining=4),Epoch(0,5))
        self.assertTrue(s.should_probe(0))
        s.record(0,False,Observation(.7,1.,1.,0.))
        for t in range(1,5):self.assertFalse(s.should_probe(t))

    def test_clock_and_errors(self):
        s=ProbeScheduler(ComputePolicy(),Epoch(0,32))
        with self.assertRaises(ValueError):s.should_probe(1)
        self.assertTrue(s.should_probe(0))
        with self.assertRaises(ValueError):s.should_probe(1)
        with self.assertRaises(ValueError):s.record(1,True)
        with self.assertRaises(ValueError):s.record(0,False)
        s.record(0,False,Observation(.7,1.,1.,.1))
        with self.assertRaises(ValueError):s.record(0,True)

    def test_invalid_inputs(self):
        for kwargs in [dict(max_checks=0),dict(max_gap=2),dict(mode="approx"),
                       dict(check_cost=float("nan")),dict(min_remaining=1)]:
            with self.assertRaises(ValueError):ComputePolicy(**kwargs)
        for v in [(1.,.5,.4,.1),(.7,-.1,.4,.1),(.7,.5,1.1,.1),(.7,.5,.4,float("inf"))]:
            with self.assertRaises(ValueError):Observation(*v)

    def test_reservation_preserves_late_witness(self):
        obs=Observation(.92,1.,1.,0.)
        results={}
        for mode in ("metabolic","metabolic_reserved"):
            s=ProbeScheduler(ComputePolicy(mode=mode),Epoch(0,192))
            for t in range(192):
                if s.should_probe(t):
                    fixed=t>=160
                    s.record(t,fixed,None if fixed else obs)
                    if fixed:break
            results[mode]=s
        self.assertFalse(results["metabolic"].admitted)
        self.assertTrue(results["metabolic_reserved"].admitted)
        self.assertLessEqual(results["metabolic_reserved"].count,16)
        self.assertGreaterEqual(results["metabolic_reserved"].probes[-1],160)

    def test_reserved_cadence_chemistry(self):
        p=ComputePolicy(mode="metabolic_reserved")
        a=ProbeScheduler(p,Epoch(0,128))
        b=ProbeScheduler(p,Epoch(0,128))
        for s in (a,b):self.assertTrue(s.should_probe(0))
        a.record(0,False,Observation(.525,1.,1.,.04))
        b.record(0,False,Observation(.92,.2,1.,.04))
        self.assertLess(a.due,b.due)

    def test_budget_random(self):
        import random
        r=random.Random(37)
        for i in range(200):
            p=ComputePolicy(max_checks=r.randint(1,32),max_gap=24)
            h=r.randint(5,512); hit=r.randrange(h)
            s=ProbeScheduler(p,Epoch(0,h))
            for t in range(h):
                if s.should_probe(t):
                    fixed=t>=hit
                    s.record(t,fixed,None if fixed else Observation(r.uniform(.35,.92),r.random(),r.random(),r.random()))
                    if fixed:break
            self.assertLessEqual(s.count,p.max_checks)
            if s.admitted:self.assertGreaterEqual(s.probes[-1],hit)
            self.assertEqual(len(set(s.probes)),s.count)

if __name__=="__main__":unittest.main()
