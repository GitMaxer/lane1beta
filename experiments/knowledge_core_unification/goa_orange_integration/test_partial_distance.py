import unittest
import numpy as np
from ..goa_orange.test_cross_space_ranked import rectangular_world
from ..goa_orange.cross_space_ranked import align_ranked
from .partial_distance import bounds,rank_partial_conditional

class PartialTests(unittest.TestCase):
    def test_exact_conditional_ball_contains_random_completions(self):
        rng=np.random.default_rng(42);u=np.linalg.qr(rng.normal(size=(6,6)))[0];Q=u[:,:2].T;o=np.zeros(6);z=np.array([.2,.25]);query=np.array([.2,.1,.1,.1,.1,.1]);b=bounds(Q,o,z,query,radius=1.,epsilon=.05)
        for _ in range(1000):
            dz=rng.normal(size=2);dz=dz/max(1e-12,np.linalg.norm(dz))*.05*rng.random();rest=rng.normal(size=4);rest=rest/np.linalg.norm(rest)*np.sqrt(1.-np.sum((z+dz)**2))*rng.random();x=(z+dz)@Q+rest@u[:,2:].T;d=np.sum((x-query)**2)
            self.assertLessEqual(b.lower,d);self.assertLessEqual(d,b.upper)
        self.assertEqual(b.unknown_rank,4)
        with self.assertRaises(ValueError):bounds(Q,o,[2.,3.],query,radius=1.,epsilon=.05)

    def test_actual_ranked_hkb_query_refuses_unknown_winner(self):
        b,s,a,f,c,h,*_=rectangular_world(ds=6,dt=4,nfit=24,ncal=6);m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,ranks=(1,2),tolerance=.045,min_cal_coverage=.3).candidate;self.assertIsNotNone(m)
        before=b.dumps();r=rank_partial_conditional(b,a,m,h,c[0],epsilon=.055);self.assertEqual(before,b.dumps());self.assertEqual(len(r.candidates),len(h));self.assertTrue(all(x.bounds.unknown_rank==2 and not x.execution_permitted for x in r.candidates))
        self.assertEqual(r.hkb_calls,2*(len(f)+len(c))+len(h)+1)
        partial=rank_partial_conditional(b,a,m,(*h,'unknown'),c[0],epsilon=.055);self.assertIsNone(partial.conditional_winner);self.assertEqual(partial.status,'partial_scope')
        p=a.region('target').point(c[0]);b.revoke(p.pins[0]);self.assertEqual(rank_partial_conditional(b,a,m,h,c[0],epsilon=.055).status,'stale_query_anchor')

if __name__=='__main__':unittest.main()
