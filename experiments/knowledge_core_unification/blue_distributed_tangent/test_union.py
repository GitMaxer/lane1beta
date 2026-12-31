import unittest
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .manifold import fit,ManifoldMemory
from .manifold_union import fit_union
from .union_world import calibration,held,draw
from .manifold_world import write
from .orthogonal import OrthoMemory

class UnionTests(unittest.TestCase):
    def test_fit_cal_union_and_reject_spurious(self):
        for seed in (9901,9907):
            b=calibration(seed);u=fit_union(b,HOME,"sense",seed=seed+10)
            g=fit(b,HOME,"sense")
            self.assertTrue(u.charts);self.assertLessEqual(len(u.charts),2)
            self.assertTrue(all(c.rank<g.rank for c in u.charts))
            self.assertTrue(all(r["cal_support"]>=8 for r in u.receipts if r["accepted"]))
            null=fit_union(calibration(seed, false=True),HOME,"sense",seed=seed+10)
            self.assertFalse(null.charts)
    def test_exact_local_geometry_and_full_fallback(self):
        b=calibration(9901);u=fit_union(b,HOME,"sense",seed=9911)
        w,s,q=held(9901,128,.25)
        m=ManifoldMemory.acquire(w,("sense",),u.charts);o=OrthoMemory.acquire(w,("sense",))
        self.assertEqual(m.allocation()["compressed"],96)
        keys=tuple(address(Query.parse(x)) for x in q.values())
        a=m.read_batch(keys);r=o.read_batch(keys)
        for k in keys:np.testing.assert_allclose(values(a[k][1]),values(r[k][1]),atol=1e-10)
    def test_new_mode_and_frozen_charts(self):
        b=calibration(9901);u=fit_union(b,HOME,"sense",seed=9911)
        w,s,q=held(9901,32,0);m=ManifoldMemory.acquire(w,("sense",),u.charts)
        k=address(Query.parse(q["held-0"]));keys=tuple(address(Query.parse(x)) for x in q.values())
        prior=m.read_batch(keys);pins=tuple(c.digest for c in u.charts)
        write(w,"held-0",draw(np.random.default_rng(42),2),1);n=m.refresh()
        self.assertEqual(n.allocation()["compressed"],31)
        self.assertEqual(tuple(c.digest for c in n.charts),pins)
        for other in keys:
            if other!=k:np.testing.assert_allclose(values(prior[other][1]),values(n.recover(other)[1]),atol=1e-10)
if __name__=="__main__":unittest.main()
