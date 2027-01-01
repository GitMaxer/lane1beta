import unittest
from .interval import query,error_bound,_clip
from .complete import CompleteSession
from ..hkb.bound_world import HOME,world
from ..hkb.superposition import Memory,_probe
from ..hkb.sealed_read import SealedMemory
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route

class TestIntervals(unittest.TestCase):
    def setUp(self):
        w=world(18529,12);m=Memory.acquire(w.body,('sense',),seed=18529)
        self.session=CompleteSession(SealedMemory(m),w.body)
        f=factual(w.body,_probe((*HOME,'sense','agent','held-0','patient'))).paired
        # Drift one level and probability within simplex, giving nonzero best
        # score so an exact threshold can be placed deliberately on boundary.
        rows=list(f.rows);i,l,p=rows[0];rows[0]=(i,l,(0.2,0.3,0.5));cue=Field(tuple(rows))
        self.route=(Route(HOME,'sense','agent','patient',cue),)
    def test_distance_boundary(self):
        r=self.session.query(self.route,top_k=2,max_score=1.,min_margin=0.)
        score=r.route_outputs[0].hits[0].distance
        self.assertGreater(score,0.)
        guarded=query(self.session,self.route,top_k=1,max_score=score,min_margin=0.)
        self.assertEqual(guarded.status,'numerical_abstain');self.assertIn('distance_threshold',guarded.intervals[0].uncertainty)
        self.assertIsNone(guarded.selected);self.assertIsNone(guarded.underlying.selected);self.assertTrue(all(x.candidate is None for x in guarded.underlying.route_outputs));self.assertFalse(guarded.source_authority)
    def test_margin_boundary_just_outside(self):
        r=self.session.query(self.route,top_k=2,max_score=1.,min_margin=0.)
        a,b=r.route_outputs[0].hits[:2];gap=b.distance-a.distance
        self.assertGreater(gap,2e-8)
        guarded=query(self.session,self.route,top_k=1,max_score=1.,min_margin=gap-error_bound(.5)/2)
        self.assertEqual(guarded.status,'numerical_abstain');self.assertIn('uniqueness_margin',guarded.intervals[0].uncertainty)
    def test_score_range(self):
        lo,hi=_clip(1.5,1e-8);self.assertLess(lo,hi);self.assertGreater(lo,1.)
    def test_wide_margin_parity(self):
        r=self.session.query(self.route,top_k=2,max_score=1.,min_margin=0.)
        v=query(self.session,self.route,top_k=1,max_score=1.,min_margin=0.)
        self.assertEqual(v.status,r.status);self.assertEqual(v.selected,r.selected)
        self.assertFalse(v.execution_permitted);self.assertLess(error_bound(1.),error_bound(0.))
