import unittest
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .manifold_world import calibration,held,write
from .manifold import fit,ManifoldMemory
from .restricted import restrict,discover_restrictions
from .orthogonal import OrthoMemory

class RestrictionTests(unittest.TestCase):
    def test_partial_geometry_exact_no_unknown_fill(self):
        c=fit(calibration(10247),HOME,"sense");b,states,q=held(10247,64)
        for j,(who,s) in enumerate(states.items()):
            # Repeated known-mask patterns, no externally provided target.
            values0=sorted(s.items());subset=dict(values0[:6] if j%2 else values0[2:])
            write(b,who,subset,1)
        charts=discover_restrictions(b,("sense",),(c,))
        self.assertGreater(len(charts),1)
        m=ManifoldMemory.acquire(b,("sense",),charts);o=OrthoMemory.acquire(b,("sense",))
        self.assertEqual(m.allocation()["compressed"],64)
        ks=tuple(address(Query.parse(x)) for x in q.values())
        a=m.read_batch(ks);r=o.read_batch(ks)
        for k in ks:
            self.assertEqual(a[k][1].mask.bit_count(),6)
            self.assertEqual(a[k][1].mask,r[k][1].mask)
            np.testing.assert_allclose(values(a[k][1]),values(r[k][1]),atol=1e-10)
    def test_unknown_mask_refuse(self):
        chart=fit(calibration(10247),HOME,"sense")
        unknown=next(i for i in range(64) if not chart.mask>>i&1)
        with self.assertRaises(ValueError):restrict(chart,chart.mask|(1<<unknown))
if __name__=="__main__":unittest.main()
