"""Known synthetic laws (not actual Flat) and adversarial isolation contracts."""
import sys
from pathlib import Path
from dataclasses import replace
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import core as c
from experiments.multidimensional_knowledge.hmt13_adaptive_resonance.test_adaptive import synthetic
h,m=c.h,c.m


def panels(seed=0):
    rng=np.random.default_rng(seed)
    groups=[]
    for split in range(3):
        records=[]
        for owner in range(2):
            for i in range(8):
                kind=i%2;f=np.full(c.D,(-.7 if kind==0 else .7))+rng.uniform(-.015,.015,c.D)
                sid=f"{seed}-{split}-{owner}-{i}"
                source=c.Snapshot(f"owner-{split}-{owner}",f"weight-{split}-{owner}",sid,10+10*i,(i,split),f"plan-{sid}",f)
                events=(3,6) if kind==0 else (4,7)
                labels=tuple(c.E if k in events else c.N for k in range(1,c.H+1))
                records.append(c.Example(source,labels,"witness-"+sid))
        groups.append(tuple(records))
    return groups


def synthetic_campaign():
    rows=[]
    for seed in range(8):
        fit,cal,held=panels(seed);model=c.fit(fit);calib=c.calibrate(model,cal)
        for e in held:
            ticket=c.forecast(model,calib,e.source);p,_=c.probabilities(model,e.source,prior_only=True)
            rows.append(dict(seed=seed,admitted=ticket.admitted,matched=c.matched(ticket.calendar,e.labels),
                brier=c.brier(ticket.probabilities,e.labels),prior=c.brier(p,e.labels),ticket_sha=ticket.identity))
    return dict(origin="synthetic",examples=len(rows),admitted=sum(r["admitted"] for r in rows),matched=sum(r["matched"] for r in rows),
                mean_brier=float(np.mean([r["brier"] for r in rows])),mean_prior_brier=float(np.mean([r["prior"] for r in rows])),rows=rows)


class Contracts(unittest.TestCase):
    def test_known_local_clock_and_calibration(self):
        fit,cal,held=panels();model=c.fit(fit);seal=c.calibrate(model,cal)
        self.assertEqual(seal.status,"empirical_calibrated")
        for example in held:
            v=c.forecast(model,seal,example.source);p,_=c.probabilities(model,example.source,prior_only=True)
            self.assertTrue(v.admitted);self.assertTrue(c.matched(v.calendar,example.labels))
            self.assertLess(c.brier(v.probabilities,example.labels),c.brier(p,example.labels))
            self.assertEqual(v.identity,c.forecast(model,seal,example.source).identity)

    def test_weight_and_form_leakage(self):
        fit,cal,held=panels();model=c.fit(fit)
        for key in ("owner","weight_sha","form","source_sha"):
            bad=replace(cal[0],source=replace(cal[0].source,**{key:getattr(fit[0].source,key)}))
            with self.assertRaises(ValueError):c.calibrate(model,(bad,*cal[1:]))
        with self.assertRaises(ValueError):c.fit(fit[:8])
        with self.assertRaises(ValueError):c.fit((fit[0],*fit))
        with self.assertRaises(ValueError):c.calibrate(replace(model,scale=model.scale*2),cal)
        bad=replace(fit[0],source=replace(fit[0].source,source_sha="new-id",tick=999))
        with self.assertRaises(ValueError):c.fit((bad,*fit))
        seal=c.calibrate(model,cal)
        for key in ("owner","weight_sha","form","source_sha"):
            with self.assertRaises(ValueError):c.forecast(model,seal,replace(held[0].source,**{key:getattr(cal[0].source,key)}))

    def test_calibration_refuses_counterexamples_and_abstention(self):
        fit,cal,held=panels();model=c.fit(fit)
        reversed_labels=tuple(replace(e,labels=tuple(c.B for _ in e.labels)) for e in cal)
        seal=c.calibrate(model,reversed_labels);v=c.forecast(model,seal,held[0].source)
        self.assertEqual(seal.status,"calibration_refused");self.assertFalse(v.admitted)
        # Far outside both physical clusters; support must not be hidden.
        x=np.tile([-1.,1.],10);seal=c.calibrate(model,cal)
        v=c.forecast(model,seal,replace(held[0].source,features=x))
        self.assertFalse(v.admitted);self.assertEqual(v.status,"out_of_support")
        # Falsified calibration identity is re-derived, never silently accepted.
        with self.assertRaises(ValueError):c.forecast(model,replace(seal,threshold=.45,status="fake"),held[0].source)

    def test_calendar_no_overlap_or_inverted_control(self):
        p=np.zeros((8,3));p[:,c.B]=1.
        self.assertEqual(c.choose(p,.45).aligned,())
        for i in (0,1,2,3):p[i]=(0.52,.47,.01)
        v=c.choose(p,.45);self.assertEqual(len(v.early),2)
        self.assertFalse(set(v.early)&set(v.aligned));self.assertTrue(all(x<y for x,y in zip(v.early,v.aligned)))
        with self.assertRaises(ValueError):c.Calendar((2,),(1,),.5)

    def test_frozen_calendar_physical_validation(self):
        # Synthetic HMT13 frames exercise the physical checker, not a native result.
        from experiments.multidimensional_knowledge.hmt14_predictive_horizon.contracts import verify_physical
        z,bank,b,p,o=synthetic();source=c.snapshot(z.r,bank,b,p,"weight")
        fit,cal,held=panels();model=c.fit(fit);seal=c.calibrate(model,cal);ticket=c.forecast(model,seal,held[0].source)
        ticket=replace(ticket,snapshot_sha=source.identity,calendar=c.Calendar(o.schedule.early,o.schedule.aligned,.8))
        o=replace(o,mode="forecast",origin="native")
        self.assertEqual(verify_physical(b,p,source,ticket,o).physical_ticks,112)
        for bad in (replace(o,physical_ticks=104),replace(o,schedule=replace(o.schedule,early=(1,4))),replace(o,phases=o.phases[:1])):
            with self.assertRaises(ValueError):verify_physical(b,p,source,ticket,bad)
        with self.assertRaises(ValueError):verify_physical(b,p,source,replace(ticket,snapshot_sha="wrong"),o)

    def test_portable_factor_metric_guard(self):
        from experiments.multidimensional_knowledge.hmt14_predictive_horizon.verify import _check_physical_evaluation
        z,bank,b,p,o=synthetic();e=m.assess(z.r,bank,b,p,o,target=10);stored=c.t._json_data(e)
        self.assertEqual(_check_physical_evaluation(o,e,stored,10,False),(e.evidence_sha,True))
        stored["contrasts"][0]["aligned_factor"]["relative_residual"]+=1.5e-12
        with self.assertRaises(ValueError):_check_physical_evaluation(o,e,stored,10,True)
        def rehash():
            stored["evidence_sha"]=h._digest(o.identity,10,stored["integrity"],stored["contrasts"],stored["coherence"],stored["status"])
        rehash()
        self.assertFalse(_check_physical_evaluation(o,e,stored,10,True)[1])
        with self.assertRaises(ValueError):_check_physical_evaluation(o,e,stored,10,False)
        stored["contrasts"][0]["aligned_factor"]["relative_residual"]+=1e-6
        rehash()
        with self.assertRaises(ValueError):_check_physical_evaluation(o,e,stored,10,True)

    def test_physical_snapshot_and_protected_credit(self):
        z,bank,b,p,o=synthetic();source=c.snapshot(z.r,bank,b,p,"real-weight-sha")
        self.assertEqual(source.features.shape,(20,));self.assertEqual(source.identity,c.snapshot(z.r,bank,b,p,"real-weight-sha").identity)
        fit,cal,held=panels();model=c.fit(fit);seal=c.calibrate(model,cal);ticket=c.forecast(model,seal,held[0].source)
        e=m.assess(z.r,bank,b,p,o,target=10)
        ticket=replace(ticket,snapshot_sha=source.identity,calendar=c.Calendar(o.schedule.early,o.schedule.aligned,.8))
        good=c.reserve_credit(o,e,p,source,ticket,target=10)
        self.assertEqual(good.status,"source_disjoint_hypothesis_only")
        refused=c.reserve_credit(o,e,p,source,replace(ticket,admitted=False),target=10)
        self.assertEqual(refused.status,"not_calibrated")
        z,bank,b,p,o=synthetic("metabolic");e=m.assess(z.r,bank,b,p,o,target=10)
        source=c.snapshot(z.r,bank,b,p,"real-weight-sha");ticket=replace(ticket,snapshot_sha=source.identity)
        q=c.reserve_credit(o,e,p,source,ticket,target=10)
        self.assertGreater(q.max_reserve_loss,c.RESERVE_LIMIT);self.assertEqual(q.status,"metabolic_reserve_refused")


if __name__=="__main__":unittest.main()
