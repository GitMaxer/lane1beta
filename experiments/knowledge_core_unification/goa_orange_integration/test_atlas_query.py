import unittest
import numpy as np
from ..goa_orange.test_cross_space import world
from ..goa_orange.cross_space import align
from ..goa_orange_geometry.geometry import ProductChart,ContextMetric
from .region import Region,QueryRegion,SourcePin
from .atlas_query import rank_atlas,rank_atlas_batch
from dataclasses import replace

class TestAtlasQuery(unittest.TestCase):
    def setUp(self):
        self.body,_,self.atlas,fit,cal,self.hold,*_=world(width=4)
        self.m=align(self.atlas,'left','right',fit_anchors=fit,validation_anchors=cal,tolerance=1e-8).candidate
        self.target=self.atlas.region('right')

    def test_exact_native_hkb_batch_and_lineage(self):
        before=self.body.dumps(); r=rank_atlas(self.body,self.atlas,self.m,self.hold,self.hold[0])
        self.assertEqual(r.status,'candidate_only');self.assertEqual(r.candidates[0].anchor,self.hold[0])
        self.assertIn(self.target.point(self.hold[0]).pins[0],r.candidates[0].pins)
        self.assertFalse(any(c.execution_permitted for c in r.candidates))
        self.assertEqual(r.hkb_calls,len(self.atlas.region('left').receipts)+len(self.target.receipts))
        self.assertEqual(before,self.body.dumps())

    def test_same_geometry_metric_and_filter(self):
        m=ContextMetric(ProductChart((2,2),(0.,0.)),np.ones((1,2)),self.m.digest,('effect-diagnostic-only',))
        baseline=rank_atlas(self.body,self.atlas,self.m,self.hold,self.hold[0]);
        r=rank_atlas(self.body,self.atlas,self.m,self.hold,self.hold[0],metric=m,shares=[1.])
        self.assertEqual([x.anchor for x in baseline.candidates],[x.anchor for x in r.candidates])
        np.testing.assert_allclose([x.squared_distance for x in baseline.candidates],[x.squared_distance for x in r.candidates],rtol=0,atol=1e-16)
        self.assertEqual(r.candidates[0].metric_evidence,('effect-diagnostic-only',))
        q=np.asarray(self.target.point(self.hold[0]).coordinate); pin=SourcePin('goa.map',self.m.digest)
        region=QueryRegion(Region('right',np.eye(4),q-1e-5,q+1e-5,(pin,)))
        filtered=rank_atlas(self.body,self.atlas,self.m,self.hold,self.hold[0],region_filter=region)
        self.assertEqual([c.anchor for c in filtered.candidates],[self.hold[0]])
        self.assertEqual(len(filtered.refusals),len(self.hold)-1)

    def test_multi_query_batch_retains_exact_results(self):
        singles=[rank_atlas(self.body,self.atlas,self.m,self.hold,k)for k in self.hold]
        b=rank_atlas_batch(self.body,self.atlas,self.m,self.hold,self.hold)
        self.assertEqual(len(b.results),len(singles))
        for r,s in zip(b.results,singles):self.assertEqual(r,replace(s,hkb_calls=0,hkb_inspected=0))
        self.assertEqual(sum(r.hkb_calls for r in singles),len(singles)*b.hkb_calls)
        with self.assertRaises(ValueError):rank_atlas_batch(self.body,self.atlas,self.m,self.hold,(self.hold[0],self.hold[0]))

    def test_source_staleness_and_foreign_map(self):
        self.body.revoke(self.target.point(self.hold[0]).pins[0]); r=rank_atlas(self.body,self.atlas,self.m,self.hold,self.hold[0]);self.assertEqual(r.status,'stale_hkb_regions');self.assertFalse(r.candidates)
        m=ContextMetric(ProductChart((4,),(0.,)),np.ones((1,1)),'foreign',('effect',))
        with self.assertRaises(ValueError):rank_atlas(self.body,self.atlas,self.m,self.hold,self.hold[0],metric=m,shares=[1.])

if __name__=='__main__':unittest.main()
