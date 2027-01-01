"""Numerical, provenance, resource and immutable layout contract tests."""
from dataclasses import replace
import json
import unittest
import numpy as np

from experiments.knowledge_core_unification.hmce.vsa2_projector.metric_geometry import (
    pairwise_sq,screening_sq,movement_cost,dimension_report)
from experiments.knowledge_core_unification.hmce.vsa2_projector.resonant_binding import (
    learn_layout,choose_width,ResonantMemory,MetabolicState,metabolism_from_arrays,fwht)
from experiments.knowledge_core_unification.hmce.vsa2_projector.resonance_benchmark import (
    episodes,PATHS,HIGH,LOW,REST,route_reference)
from experiments.knowledge_core_unification.hmce.vsa2_projector.morph_benchmark import Stream
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import Catalog,Refused
from experiments.knowledge_core_unification.hmce.vsa2_projector.grounding import Key
from experiments.knowledge_core_unification.hmce.vsa2_projector.bridge import resonant_navigation


class GeometryContracts(unittest.TestCase):
    def test_pairwise_stable_near_duplicates(self):
        rng=np.random.default_rng(16)
        x=np.vstack([np.zeros((1,64)),1e8+rng.normal(0,.001,(66,64)),np.full((1,64),-1e8)])
        delta=x[:,None,:]-x[None,:,:]
        expected=np.einsum("ijk,ijk->ij",delta,delta)
        d=pairwise_sq(x)
        np.testing.assert_allclose(d,expected,rtol=1e-12,atol=1e-14)
        np.testing.assert_array_equal(d[1:-1,1:-1],expected[1:-1,1:-1])
        self.assertTrue(np.all(d[~np.eye(len(x),dtype=bool)]>0))
        np.testing.assert_allclose(pairwise_sq(x[:10],x[10:]),expected[:10,10:],rtol=1e-12,atol=1e-14)
    def test_squared_screen_preserves_boundary(self):
        x=np.array([[3.,4.],[3.,4.],[3.,4.],[0,0.]])
        limits=np.array([5.,np.nextafter(5.,0),np.nextafter(5.,np.inf),0.])
        expected=np.array([np.linalg.norm(row)>r for row,r in zip(x,limits)])
        np.testing.assert_array_equal(screening_sq(x,limits),expected)
    def test_three_metrics_separate(self):
        self.assertEqual(movement_cost([1,1],[4,5]),{"l2_sq":25.,"l2":5.,"l1":7.,"linf":4.})
        costs=movement_cost([1,1],[4,5],speed=[3,2])
        self.assertEqual(costs["l1"],3.);self.assertEqual(costs["linf"],2.)
        with self.assertRaises(ValueError):movement_cost([0,0],[1,1],speed=[1,0])
    def test_dimension_is_not_width(self):
        rng=np.random.default_rng(41);x=rng.dirichlet([1,1,1],size=128)
        ranks=[]
        for width in (256,512):
            y=np.stack([fwht(np.pad(row,(0,width-3))) for row in x])
            r=dimension_report(y[:80],y[80:]);ranks.append(r["fit_numeric_rank"])
            self.assertEqual(r["ambient_width"],width)
            self.assertLess(r["held_relative_squared_residual"],1e-20)
        self.assertEqual(ranks,[2,2])
    def test_fwht_self_inverse_norm(self):
        rng=np.random.default_rng(42)
        for width in (256,512):
            x=rng.normal(size=width);y=fwht(x)
            np.testing.assert_allclose(fwht(y),x,atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(x)),float(np.linalg.norm(y)),places=12)
    def test_route_cache_retention_and_invalidation(self):
        s=Stream(2058);c=Catalog("route-test")
        s.birth(c,(0,1))
        q=s.mixed((0,1,2),8)
        before=c.digest()
        for w in q:self.assertEqual(c.route(w.point,w.context),route_reference(c,w.point,w.context))
        self.assertEqual(c.digest(),before)
        protect=[w for w in s.mixed((0,1),12) if c.route(w.point,w.context).status=="routed"]
        s.birth(c,(2,),protect)
        for w in q:self.assertEqual(c.route(w.point,w.context),route_reference(c,w.point,w.context))
        restored=Catalog.restore(c.snapshot())
        for w in q:self.assertEqual(restored.route(w.point,w.context),c.route(w.point,w.context))
    def test_bad_metric_shape(self):
        with self.assertRaises(ValueError):pairwise_sq([[1.]],[[1.,2.]])
        with self.assertRaises(ValueError):pairwise_sq([[np.nan]])


class ResonanceContracts(unittest.TestCase):
    def setUp(self):
        self.s=Stream(2059);self.c=Catalog("resonant-contract")
        self.s.birth(self.c,(0,1))
        self.fit,self.cal,self.held=episodes(2059,self.s.context)
        self.layout=learn_layout(self.c.namespace,self.s.context,self.fit,self.cal)
        self.m=ResonantMemory(self.c.namespace,self.s.context)
        self.m.install(self.layout,expected_digest=self.m.digest())
    def items(self,paths,base="episode"):
        return [(Key(base+str(i),self.s.context,p,1),self.s.samples(i%2,1)[0]) for i,p in enumerate(paths)]
    def test_held_adaptive_width(self):
        for e in self.held:
            high=choose_width(self.layout,e.paths,HIGH);low=choose_width(self.layout,e.paths,LOW)
            self.assertEqual(high["width"],256 if len(e.paths)==3 else 512)
            self.assertEqual(low["width"],256 if len(e.paths)==3 else None)
        self.assertIsNone(choose_width(self.layout,self.held[-1].paths,HIGH,max_width=256)["width"])
    def test_provenance_overlap_and_inferred(self):
        with self.assertRaises(Refused):
            learn_layout(self.c.namespace,self.s.context,self.fit,self.cal+[self.fit[0]])
        with self.assertRaises(Refused):
            learn_layout(self.c.namespace,self.s.context,[replace(self.fit[0],origin="inferred")]+self.fit[1:],self.cal)
    def test_repeated_and_unknown_role_fail_closed(self):
        for roles in ((PATHS[0],PATHS[0]),(("unseen",),)):
            self.assertIsNone(choose_width(self.layout,roles,HIGH)["width"])
        before=self.m.digest()
        r=self.m.append(self.c,self.items((PATHS[0],PATHS[0])),HIGH,expected_digest=before)
        self.assertIsNone(r["width"]);self.assertEqual(self.m.digest(),before)
    def test_width_budget_preserves_identity(self):
        m,c=self.m,self.c;items=self.items(self.held[-1].paths);theta=m.theta();before=m.digest()
        self.assertIsNone(m.append(c,items,LOW,expected_digest=before)["width"])
        self.assertEqual(m.digest(),before)
        r=m.append(c,items,HIGH,expected_digest=before)
        self.assertEqual(r["width"],512);snapshot=m.digest()
        for k,w in items:
            high=m.read(c,k,HIGH);self.assertLess(np.linalg.norm(np.asarray(high["point"])-w.point),1e-8)
            self.assertEqual(m.read(c,k,LOW)["status"],"deferred_metabolic_budget")
            self.assertIsNone(m.read(c,k,REST)["point"])
            self.assertEqual(m.read(c,k,HIGH),high)
        self.assertEqual(snapshot,m.digest());self.assertEqual(theta,m.theta())
    def test_layout_revision_history_and_snapshot(self):
        m,c=self.m,self.c;items=self.items(self.held[0].paths)
        m.append(c,items,HIGH,expected_digest=m.digest())
        values=[m.read(c,k,HIGH) for k,w in items]
        f,cal,_=episodes(2059,self.s.context,revision=2)
        new=learn_layout(c.namespace,self.s.context,f,cal,revision=2)
        self.assertNotEqual(new.width(256).slots,self.layout.width(256).slots)
        m.install(new,expected_digest=m.digest())
        self.assertEqual(values,[m.read(c,k,HIGH) for k,w in items])
        restored=ResonantMemory.restore(m.snapshot())
        self.assertEqual(values,[restored.read(c,k,HIGH) for k,w in items])
        p=json.loads(m.snapshot());p["payload"]["segments"][0]["bundle"][0]+=1.
        with self.assertRaises(Refused):ResonantMemory.restore(json.dumps(p))
    def test_atlas_revision_preserves_grounded_identity(self):
        m,c,s=self.m,self.c,self.s;items=self.items(self.held[0].paths)
        m.append(c,items,HIGH,expected_digest=m.digest())
        values=[m.read(c,k,HIGH) for k,w in items]
        ref=c.route(s.w.centers[0],s.context).candidates[0].chart
        c.refine(ref,[w.observation() for w in s.samples(0,128)],
            [w.observation() for w in s.samples(0,48)],[w.observation() for w in s.samples(4,48)])
        self.assertEqual(values,[m.read(c,k,HIGH) for k,w in items])

    def test_append_atomic_duplicate_inferred_and_stale(self):
        m,c=self.m,self.c;items=self.items(self.held[0].paths);before=m.digest()
        with self.assertRaises(Refused):m.append(c,items,HIGH,expected_digest="wrong")
        with self.assertRaises(Refused):m.append(c,[(items[0][0],replace(items[0][1],origin="inferred"))],HIGH,expected_digest=before)
        self.assertEqual(m.digest(),before)
        m.append(c,items,HIGH,expected_digest=before);after=m.digest()
        with self.assertRaises(Refused):m.append(c,items,HIGH,expected_digest=after)
        self.assertEqual(m.digest(),after)
    def test_reused_layout_evidence_refused(self):
        m=self.m;before=m.digest()
        duplicate=learn_layout(self.c.namespace,self.s.context,self.fit,self.cal,revision=2)
        with self.assertRaises(Refused):m.install(duplicate,expected_digest=before)
        self.assertEqual(m.digest(),before)
    def test_no_per_entry_coordinate_payload(self):
        m,c=self.m,self.c;items=self.items(self.held[0].paths)
        m.append(c,items,HIGH,expected_digest=m.digest())
        s=json.loads(m.snapshot())["payload"]["segments"][0]
        self.assertEqual(len(s["bundle"]),256)
        self.assertTrue(all("coords" not in e and "point" not in e for e in s["entries"]))
        for k,w in items:
            self.assertEqual(m.read(c,replace(k,roles=k.roles[::-1]),HIGH)["status"],"unknown")
    def test_metabolic_adapter_and_rest_frame(self):
        a=np.array([.8,1.]);d=np.array([.1,.2])
        high=metabolism_from_arrays(a,d,a,d)
        low=metabolism_from_arrays(a*.5,d+.5,a,d)
        self.assertEqual(high.ceiling(),512);self.assertEqual(low.ceiling(),256)
        w=self.s.samples(0,1)[0];before=self.c.digest();old=self.m.digest()
        f=resonant_navigation(self.c,self.m,w.point,w.context,REST)
        self.assertIsNone(f["navigation"]);self.assertFalse(f["memory_write_grant"])
        self.assertIsNone(f["factual_authority"]);self.assertEqual(f["dimensions"]["microzone_affine_dimension"],2)
        self.assertIsNone(f["dimensions"]["intrinsic_chart_dimension"])
        json.dumps(f,allow_nan=False)
        self.assertEqual(self.c.digest(),before);self.assertEqual(self.m.digest(),old)

if __name__=="__main__":unittest.main()
