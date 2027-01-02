import unittest
import numpy as np
from .nonlinear_phase_constraints import PhasePredicate,refine_phase_constraints,independent_bounds,evaluate_point,_children,_prepare,_bounds
from ..goa_orange_integration.current_phase_image import PhaseBasis,phase_image
from ..goa_orange_integration.phase_fractional_geometry import fractional_lifted_arc
from ..goa_orange_integration.phase_arc_geometry import exact_phase,resonance_bounds
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope
from .cross_space import _SIMPLEX

class NonlinearPhaseTests(unittest.TestCase):
    def test_exact_common_source_cancels(self):
        e=TriangleEnvelope((0,),(0,));a=PhaseBasis(np.array([[2.,1.]]),np.zeros(1));p=PhasePredicate(a,np.zeros(1),.99,right=a)
        self.assertEqual(independent_bounds(e,(p,))[2],0)
        self.assertEqual(refine_phase_constraints(e,(p,))[0].status,'all_satisfy')
    def test_disjoint_phase_constraints_resolved_by_subdivision(self):
        e=TriangleEnvelope((0,),(0,));a=PhaseBasis(np.array([[.25,0.]]),np.zeros(1))
        # Two narrow non-overlapping cosine neighborhoods: no single
        # source point can give both phases close to different query phases.
        p=(PhasePredicate(a,np.asarray([-.11]),.999),PhasePredicate(a,np.asarray([.11]),.999))
        d=refine_phase_constraints(e,p,caps=(1,17,65));self.assertEqual(d[0].status,'unresolved');self.assertEqual(d[-1].status,'none_satisfy')
    def test_exact_subtriangle_cover_and_full_oracle(self):
        e=TriangleEnvelope((2,),(3,));V=e.vertices;ch=_children(V,0)
        self.assertTrue(np.all(ch>=0));np.testing.assert_array_equal(ch.sum(-1),np.ones((4,1,3)))
        rng=np.random.default_rng(42);p=PhasePredicate(PhaseBasis(np.asarray([[3.2,-4.1],[.5,1.]]),np.asarray([.2,-.4])),np.asarray([.1,.3]),.1)
        d=refine_phase_constraints(e,(p,));x=(rng.dirichlet(np.ones(3),1000)@V[0])@_SIMPLEX
        if d[-1].status!='unresolved':self.assertTrue(all(evaluate_point(v,(p,))==(d[-1].status=='all_satisfy')for v in x))
        for v in d:self.assertLessEqual(v.evaluated_nodes,65);self.assertEqual(v.logical_bits,4)
    def test_bounds_match_g85_and_period_wrap(self):
        e=TriangleEnvelope((1,),(2,));a=PhaseBasis(np.asarray([[5.,-3.],[.2,.7]]),np.asarray([.8,-1.3]));p=PhasePredicate(a,np.zeros(2),0.)
        q=_prepare((p,),1);l,h,_,_=_bounds(q,e.vertices[None]);g=resonance_bounds(exact_phase(np.zeros(2)),fractional_lifted_arc(phase_image(e,a),1,1))
        self.assertLessEqual(l[0,0],g.lower+2e-8);self.assertGreaterEqual(h[0,0],g.upper-2e-8)
    def test_invalid_budget_and_unknown(self):
        e=TriangleEnvelope((0,),(0,));a=PhaseBasis(np.asarray([[2.,1.]]),np.zeros(1));p=PhasePredicate(a,np.zeros(1),0.)
        with self.assertRaises(ValueError):refine_phase_constraints(e,(p,),caps=(2,))
        self.assertEqual(refine_phase_constraints(e,(p,),caps=(1,))[-1].status,'unresolved')
    def test_cached_matches_recompute_and_active_safe(self):
        r=np.random.default_rng(42);e=TriangleEnvelope((1,1),(3,2));a=PhaseBasis(r.normal(size=(8,4)),r.normal(size=8));b=PhaseBasis(r.normal(size=(8,4)),r.normal(size=8));ps=(PhasePredicate(a,np.zeros(8),0.,right=b),PhasePredicate(a,np.zeros(8),-.2))
        d=refine_phase_constraints(e,ps);c=refine_phase_constraints(e,ps,cached=True)
        for v,w in zip(d,c,strict=True):self.assertEqual((v.status,v.evaluated_nodes,v.split_nodes,v.all_leaves,v.none_leaves,v.unresolved_leaves),(w.status,w.evaluated_nodes,w.split_nodes,w.all_leaves,w.none_leaves,w.unresolved_leaves))
        self.assertGreaterEqual(c[-1].frontier_bytes,d[-1].frontier_bytes)
        active=refine_phase_constraints(e,ps,active=True)
        for z in (d[-1],c[-1],active[-1]):
            if z.status!='unresolved':
                for _ in range(100):
                    x=np.concatenate(tuple((r.dirichlet(np.ones(3))@v)@_SIMPLEX for v in e.vertices));self.assertEqual(evaluate_point(x,ps),z.status=='all_satisfy')
    def test_many_wrapped_domains_cover_and_no_false(self):
        r=np.random.default_rng(814);strict=0
        for i in range(72):
            d=(i%5+3,(i+2)%5+3);c=tuple(int(r.integers(1<<(2*k)))for k in d);e=TriangleEnvelope(d,c)
            a=PhaseBasis(r.uniform(-8,8,(4,4)),r.uniform(-3,3,4));b=PhaseBasis(r.uniform(-8,8,(4,4)),r.uniform(-3,3,4))
            ps=(PhasePredicate(a,r.uniform(-1,1,4),(-.95,-.2,.2,.95)[i%4],1 if i%2 else -1,right=b if i%3 else None),)
            rr=refine_phase_constraints(e,ps,caps=(1,17,65),cached=i%2==0,active=i%3==0)
            for z in rr:
                self.assertEqual(z.evaluated_nodes,1+4*z.split_nodes);self.assertEqual(z.all_leaves+z.none_leaves+z.unresolved_leaves,1+3*z.split_nodes)
                if z.status!='unresolved':
                    strict+=1
                    for _ in range(24):
                        p=np.concatenate(tuple((r.dirichlet(np.ones(3))@v)@_SIMPLEX for v in e.vertices));self.assertEqual(evaluate_point(p,ps),z.status=='all_satisfy')
        self.assertGreater(strict,10)
