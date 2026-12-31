import unittest
from hashlib import sha256
import numpy as np
from .transition_graph_prior import HAPT_EDGES
from .conditional_observer_geometry import MeasuredDelta
from .adaptive_transition_graph_prior import learned_strength,channel_prior,permuted_channel_prior
class TestAdaptiveGraphPrior(unittest.TestCase):
    def test_gradient_and_cycle_controls(self):
        rows=[]
        for i in range(5):
            n={4:float(i),5:float(-i),6:float(i/2)}
            for a,s,t in HAPT_EDGES:
                source=f'{i}:{a}';v=n[t]-n[s];z=float(i)
                rows.append(MeasuredDelta(source,str(i),a,sha256(source.encode()).hexdigest(),(v,v,v,z,z,z)))
        w,f=learned_strength(rows)
        np.testing.assert_allclose(w[:3],1.,atol=1e-12);np.testing.assert_array_equal(w[3:],0.)
        x=channel_prior(HAPT_EDGES,w);wrong=permuted_channel_prior(397,w)
        np.testing.assert_allclose(np.linalg.eigvalsh(x),np.linalg.eigvalsh(wrong),atol=1e-12)
        self.assertAlmostEqual(x[0,6],-1.);self.assertEqual(x[3,9],0.)
        self.assertFalse(np.array_equal(x,wrong))
        with self.assertRaises(ValueError):learned_strength(rows+rows[:1])
    def test_finite_psd(self):
        x=channel_prior(HAPT_EDGES,[0.,.1,.2,.3,.4,1.]);np.testing.assert_array_equal(np.diag(x),1.);self.assertGreaterEqual(np.linalg.eigvalsh(x)[0],-1e-12)
        with self.assertRaises(ValueError):channel_prior(HAPT_EDGES,[0.,1.,2.,0.,0.,0.])
