import unittest
import numpy as np
from .corpus_context_bank import Packet,ContextBank,contribution
from .corpus_ppmi_primitives import prior
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .source_calibrated_spectral_scale import SourceCalibratedSpectralScale,ScaledProjectionLease
class TestSpectralScale(unittest.TestCase):
    def test_scale_scope_and_withdrawal(self):
        g=np.random.default_rng(42);n=24;k=g.normal(size=(n,64));ref=[Packet.observe('prior',[list(range(n))])];p=prior(contribution(ref[0],n,3),.75)
        def obs(key):return [Packet.observe(f'{key}{i}',[g.integers(0,n,120)])for i in range(3)]
        f,a,b,s=map(obs,('fit','calA','calB','support'));basis=ObservedProjectionBasis(p,f,width=8,seed=42,shift=0.);bp=basis.pin();scale=SourceCalibratedSpectralScale(basis,p,a,b,expected_basis=bp);sp=scale.pin();bank=ContextBank(k,basis.matrix(expected_pin=bp),ref,s,shift=0.);mp=bank.pin()
        base=ProjectionQualifiedContext(basis,bank,expected_basis=bp,expected_bank=mp);lease=ScaledProjectionLease(scale,bank,expected_scale=sp,expected_bank=mp);x=base.read(k[1],expected_basis=bp,expected_bank=mp);y=lease.read(k[1],expected_scale=sp,expected_bank=mp);self.assertIsNotNone(x);self.assertEqual(x[0],y[0]);self.assertTrue(np.array_equal(x[1]*scale._weights,y[1]))
        overlap=ContextBank(k,basis.matrix(expected_pin=bp),ref,a,shift=0.)
        with self.assertRaises(ValueError):ScaledProjectionLease(scale,overlap,expected_scale=sp,expected_bank=overlap.pin())
        q=scale.withdraw(a[0].source,expected_scale=sp,expected_source=a[0].pin);self.assertIsNone(lease.read(k[1],expected_scale=sp,expected_bank=mp));self.assertIsNone(lease.read(k[1],expected_scale=q,expected_bank=mp));self.assertEqual(base.read(k[1],expected_basis=bp,expected_bank=mp)[0],x[0])
