import unittest
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .partial_world import calibration,held
from .partial_consensus import fit_partial
from .lazy_restriction import LazyRestrictionMemory
from .orthogonal import OrthoMemory
from .manifold import ManifoldMemory
from .restricted import discover_restrictions
from .content import search
from .index_plan import IndexPlan
from .test_content import cue,compare

class LazyTests(unittest.TestCase):
    def test_exact_parent_only_with_partial_noisy_inputs(self):
        r=fit_partial(calibration(10267),HOME,"sense");self.assertIsNotNone(r.chart)
        b,s,q=held(10267,128);m=LazyRestrictionMemory.acquire(b,("sense",),(r.chart,),residual_limit=1)
        full=ManifoldMemory.acquire(b,("sense",),discover_restrictions(b,("sense",),(r.chart,)),residual_limit=1)
        o=OrthoMemory.acquire(b,("sense",));self.assertEqual(m.allocation()["compressed"],128)
        self.assertLess(m.allocation()["chart_bytes"],full.allocation()["chart_bytes"])
        keys=tuple(address(Query.parse(x)) for x in q.values());a=m.read_batch(keys);z=o.read_batch(keys)
        for k in keys:
            self.assertEqual(a[k][1].mask,z[k][1].mask);self.assertEqual(a[k][1].mask.bit_count(),7)
            np.testing.assert_allclose(values(a[k][1]),values(z[k][1]),atol=1e-10)
    def test_content_scoring_and_bounded_plan(self):
        r=fit_partial(calibration(10267),HOME,"sense");b,s,q=held(10267,64)
        m=LazyRestrictionMemory.acquire(b,("sense",),(r.chart,),residual_limit=1)
        plan=IndexPlan.compile(m,max_bytes=1<<18)
        for who in ("held-0","held-31","held-63"):
            args=(m,HOME,"sense","agent","patient",cue(s[who]))
            compare(search(*args,prune=False,reference=True),search(*args,prune=False,index_plan=plan))
if __name__=="__main__":unittest.main()
