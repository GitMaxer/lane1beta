import unittest
import numpy as np
from ..goa_orange.test_cross_space import world
from ..goa_orange.cross_space import align
from .atlas_query import rank_atlas_batch
from .region import Region,QueryRegion,SourcePin

class ScopedTests(unittest.TestCase):
    def setUp(self):
        self.body,_,self.atlas,fit,cal,self.hold,*_=world(width=4);self.map=align(self.atlas,'left','right',fit_anchors=fit,validation_anchors=cal,tolerance=1e-8).candidate

    def test_scoped_union_exact_separate_with_refusals(self):
        h=self.hold; qs=(h[0],h[1],h[2]);ss=((h[2],h[0],'unknown-1'),(h[1],h[3]),('unknown-2',h[0],h[2]))
        union=tuple(dict.fromkeys(k for s in ss for k in s));separate=[rank_atlas_batch(self.body,self.atlas,self.map,s,(q,))for q,s in zip(qs,ss)]
        batch=rank_atlas_batch(self.body,self.atlas,self.map,union,qs,candidate_sets=ss)
        self.assertEqual(batch.results,tuple(x.results[0]for x in separate));self.assertEqual(sum(x.hkb_calls for x in separate),3*batch.hkb_calls)
        self.assertEqual(batch.results[1].status,'candidate_only')

    def test_scoped_filter_and_order(self):
        h=self.hold;q=np.asarray(self.atlas.region('right').point(h[0]).coordinate);r=QueryRegion(Region('right',np.eye(4),q-1e-5,q+1e-5,(SourcePin('goa.map',self.map.digest),)))
        qs=(h[0],h[1]);ss=((h[0],h[1],'bad'),(h[2],'bad',h[0]))
        u=tuple(dict.fromkeys(k for s in ss for k in s));a=rank_atlas_batch(self.body,self.atlas,self.map,u,qs,region_filter=r,candidate_sets=ss)
        self.assertEqual(a.results,tuple(rank_atlas_batch(self.body,self.atlas,self.map,s,(q,),region_filter=r).results[0]for s,q in zip(ss,qs)))

    def test_bad_union_rejected(self):
        h=self.hold
        for ss in (((h[0],h[0]),),((h[0],),),((h[0],h[1],'bad'),)):
            with self.assertRaises(ValueError):rank_atlas_batch(self.body,self.atlas,self.map,(h[0],h[1]),(h[0],),candidate_sets=ss)

if __name__=='__main__':unittest.main()
