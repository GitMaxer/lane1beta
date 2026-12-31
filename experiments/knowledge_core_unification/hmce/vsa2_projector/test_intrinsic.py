import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.intrinsic import Evidence,partition,upper_binomial,train,evaluate
from experiments.knowledge_core_unification.hmce.vsa2_projector.intrinsic_benchmark import worlds
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_discovery import Transition,discover
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import _sha
from experiments.knowledge_core_unification.hmce.vsa2_projector.resonant_binding import MetabolicState
from experiments.knowledge_core_unification.hmce.vsa2_projector.bridge import intrinsic_navigation

class IntrinsicContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts,cls.pairs=worlds(2077)
        cls.profile,cls.report=train(*cls.parts[:3])
    def test_exact_risk(self):
        self.assertAlmostEqual(upper_binomial(0,12),1-.05**(1/12),places=12)
        self.assertEqual(upper_binomial(0,0),1)
        self.assertGreater(upper_binomial(1,12),upper_binomial(0,12))
    def test_group_disjoint(self):
        rows=self.parts
        with self.assertRaises(ValueError):train(rows[0],rows[0],rows[2])
        with self.assertRaises(ValueError):partition((rows[0],(replace(rows[1][0],source=rows[0][0].source),)))
        with self.assertRaises(ValueError):partition((rows[0],(replace(rows[1][0],group=rows[0][0].group),)))
    def test_origin(self):
        with self.assertRaises(ValueError):replace(self.parts[0][0],origin="inferred")
    def test_reconstruct_and_route(self):
        p,r=self.profile,self.report
        self.assertTrue(p.qualified);self.assertTrue(p.compression_verified)
        self.assertTrue(all(x<64 for x in r["rank"].values()))
        before=p.digest()
        held=evaluate(p,*self.parts)
        self.assertEqual(held["actual"]["correct"],48)
        self.assertEqual(held["actual"]["wrong"],0)
        self.assertEqual(before,p.digest())
    def test_shift_calibration_refuses(self):
        parts,_=worlds(2077,True);p,r=train(*parts[:3])
        self.assertFalse(p.compression_verified)
        self.assertFalse(p.qualified)
        self.assertEqual(evaluate(p,*parts)["actual"]["correct"],0)
        self.assertEqual(p.project(parts[3][0].label,parts[3][0].point)["width"],64)
    def test_calibration_rejects_even_when_route_qualified(self):
        rows,_=worlds(2079);p,r=train(*rows[:3])
        self.assertTrue(p.qualified);self.assertFalse(p.compression_verified)
        self.assertEqual(p.project(rows[3][0].label,rows[3][0].point)["width"],64)
    def test_per_query_shift_fallback(self):
        e=self.parts[3][0];g=next(g for g in self.profile.geometries if g.label==e.label)
        x=np.asarray(e.point)+np.asarray(g.basis)[-1]*100
        self.assertEqual(self.profile.project(e.label,x)["width"],64)
    def test_evidence_digest(self):
        p=self.profile;rows=self.parts
        with self.assertRaises(ValueError):evaluate(p,rows[0][1:],*rows[1:])
    def test_frozen_held_cannot_tune(self):
        p=self.profile;before=p.digest();r=evaluate(p,*self.parts)
        changed=tuple(replace(e,point=np.asarray(e.point)+10) for e in self.parts[3])
        evaluate(p,*self.parts[:3],changed)
        self.assertEqual(before,p.digest())
    def test_anonymous_roles(self):
        r=discover(*self.pairs)
        self.assertTrue(r["qualified"]);self.assertEqual(r["held_admitted"],48)
        self.assertEqual(r["held_raw"]["foil"],0)
        stripped=tuple(tuple(Transition(replace(p.start,label="irrelevant"),replace(p.end,label=None)) for p in rows) for rows in self.pairs)
        self.assertEqual(r,discover(*stripped))
    def test_pair_overlap(self):
        with self.assertRaises(ValueError):discover(self.pairs[0],self.pairs[0],*self.pairs[2:])
    def test_cost_geometry_calibrates_parallel_motion(self):
        from experiments.knowledge_core_unification.hmce.vsa2_projector.cost_geometry import PathEvent,fit_cost
        rng=np.random.default_rng(202)
        parts=[]
        for part in range(3):
            rows=[]
            for i in range(32):
                d=rng.uniform(0,1,64)*rng.uniform(.1,.8 if part else 1.)
                a=_sha([part,i]);rows.append(PathEvent(a,_sha([a,1]),np.zeros(64),d,2+3*float(d.max()),"synthetic_time"))
            parts.append(rows)
        p,r=fit_cost(*parts);self.assertEqual(p.metric,"linf");self.assertTrue(p.qualified)
        self.assertEqual(p.predict(np.zeros(64),np.ones(64)*.1,MetabolicState(.5,.4),512)["status"],"deferred_metabolic_budget")
        ans=p.predict(np.zeros(64),np.ones(64)*.1,MetabolicState(.9,.1),256)
        self.assertAlmostEqual(ans["cost"],2.3);self.assertFalse(ans["energy_claim"])
        with self.assertRaises(ValueError):fit_cost(parts[0],parts[0],parts[2])
    def test_bridge_no_authority(self):
        e=self.parts[3][0];p=self.profile
        hi=intrinsic_navigation(p,e.point,MetabolicState(.9,.1))
        lo=intrinsic_navigation(p,e.point,MetabolicState(.1,.9))
        self.assertEqual(hi["current_cue64"],list(e.point))
        self.assertTrue(hi["candidate"]["status"]=="candidate")
        self.assertEqual(lo["candidate"]["status"],"deferred_metabolic_budget")
        self.assertFalse(hi["memory_write_grant"])
        self.assertEqual(hi["dimensions"]["mathematical_cue_width"],64)
        self.assertEqual(hi["profile_sha"],lo["profile_sha"])
if __name__=="__main__":unittest.main()
