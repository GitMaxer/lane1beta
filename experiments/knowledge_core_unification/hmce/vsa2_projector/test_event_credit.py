import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.event_credit import Scope, Tick, Trace, Factorial, matched, contrast, calibrate, _independent
from experiments.knowledge_core_unification.hmce.vsa2_projector.event_credit_benchmark import world,group,correction_case,cue,trace
from experiments.knowledge_core_unification.hmce.vsa2_projector.relational_correction import propose,verify
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import _sha

class EventCreditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=world(17)
        cls.fit=[group(cls.s,i,17) for i in range(24)]
        cls.cal=[group(cls.s,i,17) for i in range(24,48)]
        cls.g,cls.r=calibrate(cls.s,cls.fit,cls.cal)

    def test_exact_native_scope_and_reuse(self):
        x=group(self.s,88,17)
        with self.assertRaises(ValueError):self.g.evaluate(self.fit[0])
        with self.assertRaises(ValueError):_independent((x,x),self.s)
        other=replace(self.s,origin="native")
        with self.assertRaises(ValueError):self.g.evaluate(group(other,89,17))
        with self.assertRaises(ValueError):Factorial(tuple(replace(t,state=_sha("other")) if i==1 else t
                                                           for i,t in enumerate(x.traces)))

    def test_contiguous_clock_and_final_source(self):
        x=group(self.s,88,17).traces[0]
        with self.assertRaises(ValueError):replace(x,ticks=x.ticks[:-1])
        with self.assertRaises(ValueError):replace(x,ticks=(replace(x.ticks[0],tick=99),*x.ticks[1:]))
        with self.assertRaises(ValueError):replace(x,ticks=(replace(x.ticks[0],source=(99,0,1,1)),*x.ticks[1:]))
        with self.assertRaises(ValueError):Tick(1,"awake",(0,1),(3,2),(0.,0,1,1),(1.,1.,1.,1.))
        with self.assertRaises(ValueError):Tick(1,"awake",(0,1),(3,2),(0,0,1,1),(1.,float("nan"),1.,1.))

    def test_stale_recurrent_and_zonal_proposal_not_event(self):
        t=Tick(1,"awake",(0,1),(9,9),(-2,-2,-2,-2),(1.,1.,1.,1.))
        self.assertEqual(t.zones,())
        t=Tick(1,"awake",(0,1),(0,0),(0,0,1,1),(1.,1.,1.,1.))
        self.assertEqual(t.zones,())
        t=Tick(1,"awake",(0,),(3,0),(0,0,-1,-1),(0.,0.,1.,1.))
        self.assertEqual(t.zones,())

    def test_repeat_and_distinct_factorial(self):
        g=group(self.s,99,17)
        with self.assertRaises(ValueError):Factorial((*g.traces[:-1],replace(g.traces[-1],cue=cue(.8,.8))))
        with self.assertRaises(ValueError):Factorial((*g.traces[:1],replace(g.traces[1],cue=g.traces[0].cue),*g.traces[2:]))
        with self.assertRaises(ValueError):Factorial((*g.traces[:1],replace(g.traces[1],source=g.traces[0].source),*g.traces[2:]))

    def test_direct_matched_scope_state_and_absolute_clock(self):
        a,b=group(self.s,88,17).traces[:2]
        for bad in (replace(b,state=_sha("foreign")),
                    replace(b,scope=replace(b.scope,origin="native")),
                    replace(b,start=b.start+1,ticks=tuple(replace(t,tick=t.tick+1) for t in b.ticks)),
                    replace(b,source=a.source)):
            with self.assertRaises(ValueError):matched((a,bad))
        with self.assertRaises(ValueError):matched(())
        with self.assertRaises(ValueError):matched((a,b),minimum=True)
        with self.assertRaises(ValueError):matched((a,b),coverage=float("nan"))
        # Group can differ for fresh same-state verification; evidence IDs cannot.
        self.assertIsNotNone(matched((a,replace(b,group="fresh independent group")))[0])

    def test_exact_clock_not_align_first_event(self):
        _,status,diag=contrast(group(self.s,85,17,"delay"))
        self.assertEqual(status,"event_or_route_mismatch")
        self.assertEqual(diag["first_event_offsets"],[2,2,2,5,2])
        self.assertEqual(diag["matched_ticks"],[5])

    def test_phase_mismatch(self):
        g=group(self.s,86,17)
        sh=replace(g.traces[-1],ticks=tuple(replace(t,phase="nrem") for t in g.traces[-1].ticks))
        _,status,_=contrast(Factorial((*g.traces[:-1],sh)))
        self.assertEqual(status,"unstable_repeat")

    def test_repeat_outside_common_support(self):
        g=group(self.s,87,17)
        t=g.traces[-1]
        f=replace(t.ticks[-1],source=(-1,-2,-2,-2))
        _,status,_=contrast(Factorial((*g.traces[:-1],replace(t,ticks=(*t.ticks[:-1],f)))))
        self.assertEqual(status,"unstable_repeat")

    def test_credit_calibrated(self):
        self.assertTrue(self.g.qualified)
        self.assertEqual(self.g.admitted_zones,(0,))
        item=self.g.evaluate(group(self.s,98,17))
        self.assertEqual(item["status"],"source_credit_candidate")
        self.assertEqual(set(item["credits"]),{"0"})

    def test_controls(self):
        for kind,expected in (("eventless","no_final_zonal_event"),("route","event_or_route_mismatch"),
                              ("unstable","unstable_repeat"),("additive","no_resolved_interaction"),
                              ("reverse","unqualified_or_direction_mismatch")):
            item=self.g.evaluate(group(self.s,99,17,kind))
            self.assertEqual(item["status"],expected)
            self.assertIsNone(item["credits"])

    def test_insufficient_groups_and_shift(self):
        g,_=calibrate(self.s,self.fit,self.cal[:1])
        self.assertFalse(g.qualified)
        g,_=calibrate(self.s,self.fit,[group(self.s,i,17,"reverse") for i in range(100,124)])
        self.assertFalse(g.qualified)
        self.assertIsNone(g.evaluate(group(self.s,130,17))["credits"])

    def test_local_response_and_protection(self):
        r=correction_case(self.s,self.g,180,17)
        self.assertEqual(r["status"],"verified_detached_candidate")
        self.assertLess(r["actual_ratio"],.01)
        self.assertFalse(r["write_authority"])
        self.assertLessEqual(r["protected_change"],r["protected_bound"])

    def test_nonlinear_protection_and_support(self):
        r=correction_case(self.s,self.g,181,17,"nonlinear")
        self.assertEqual(r["status"],"residual_or_protection_failed")
        self.assertLess(r["actual_ratio"],.01)
        self.assertGreater(r["protected_change"],r["protected_bound"])
        self.assertEqual(correction_case(self.s,self.g,182,17,"support_shift")["status"],
                         "verification_event_support_changed")
        self.assertEqual(correction_case(self.s,self.g,183,17,"locked")["status"],
                         "target_unreachable_in_protected_nullspace")

    def test_probe_direction_freshness_and_plan_forgery(self):
        name="probe/fresh"
        state=_sha("state")
        x=np.zeros(64);d=x.copy();d[0]=.08
        u=x.copy();u[0]=.12
        def tr(arm,v,groupname=name):
            return trace(self.s,groupname,state,arm,tuple(v),regime="linear")
        probes=(tr("base",x),tr("direct",d),tr("repeat",x),tr("p0+",x+u),tr("p0-",x-u))
        plan,diag=propose(self.g,probes)
        self.assertIsNotNone(plan,diag)
        with self.assertRaises(ValueError):propose(self.g,(*probes[:-1],tr("p0-",x-u/2)))
        def fresh(groupname):
            return tuple(tr(a,v,groupname) for a,v in zip(
                ("verify_base","verify_direct","verify_repeat","verify_corrected"),(x,d,x,plan.corrected)))
        with self.assertRaises(ValueError):verify(plan,fresh(name))
        forged=replace(plan,corrected=tuple(x+u))
        with self.assertRaises(ValueError):verify(forged,fresh("new"))
        self.assertEqual(verify(plan,fresh("new"))["status"],"verified_detached_candidate")

    def test_protected_partition_required(self):
        g=replace(self.g,admitted_zones=(0,1))
        self.assertEqual(correction_case(self.s,g,184,17)["status"],"no_explicit_protected_zone_partition")

if __name__=="__main__":unittest.main()
