import unittest
from hashlib import sha256
import numpy as np
from .corpus_context_bank import Packet,ContextBank,contribution
from .corpus_ppmi_primitives import prior
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .projection_basis_archive import seal,restore
from .packed_context_projection import PackedBipolarProjection
class TestBasisArchive(unittest.TestCase):
    def test_exact_restore_and_lifecycle(self):
        g=np.random.default_rng(42);n=12;k=g.normal(size=(n,64));ref=[Packet.observe('prior',[list(range(n))])];p=prior(contribution(ref[0],n,3),.75)
        fit=[Packet.observe(f'fit{i}',[g.integers(0,n,60)])for i in range(3)];support=[Packet.observe(f'support{i}',[g.integers(0,n,80)])for i in range(3)];b=ObservedProjectionBasis(p,fit,width=4,seed=12,shift=0.);bp=b.pin();kw=dict(expected_owner=bp,expected_prior=b._prior_pin,expected_fit_pins={x.source:x.pin for x in fit})
        blob,h=seal(b,expected_owner=bp);r=restore(blob,expected_archive=h,**kw);self.assertIsInstance(r.matrix(expected_pin=bp),PackedBipolarProjection);self.assertTrue(np.array_equal(r.matrix(expected_pin=bp).decode_rows(slice(None)),b.matrix(expected_pin=bp)));self.assertEqual(seal(r,expected_owner=bp),(blob,h))
        a=ContextBank(k,b.matrix(expected_pin=bp),ref,support,shift=0.);c=ContextBank(k,r.matrix(expected_pin=bp),ref,support,shift=0.);self.assertEqual(a.pin(),c.pin())
        aa=ProjectionQualifiedContext(b,a,expected_basis=bp,expected_bank=a.pin());cc=ProjectionQualifiedContext(r,c,expected_basis=bp,expected_bank=c.pin());x,y=aa.read(k[1],expected_basis=bp,expected_bank=a.pin()),cc.read(k[1],expected_basis=bp,expected_bank=c.pin());self.assertIsNotNone(x);self.assertEqual(x[0],y[0]);self.assertTrue(np.array_equal(x[1],y[1]))
        overlap=ContextBank(k,b.matrix(expected_pin=bp),ref,fit,shift=0.)
        with self.assertRaises(ValueError):ProjectionQualifiedContext(b,overlap,expected_basis=bp,expected_bank=overlap.pin())
        q=b.withdraw(fit[0].source,expected_pin=bp,expected_source=fit[0].pin);qq=r.withdraw(fit[0].source,expected_pin=bp,expected_source=fit[0].pin);self.assertEqual(q,qq);self.assertIsNone(cc.read(k[1],expected_basis=bp,expected_bank=c.pin()))
        with self.assertRaises(ValueError):restore(blob,expected_archive=h,**(kw|{'expected_owner':q}))
        corrupt=blob[:-1]+bytes([blob[-1]^1])
        with self.assertRaises(ValueError):restore(corrupt,expected_archive=sha256(corrupt).hexdigest(),**kw)
        with self.assertRaises(ValueError):restore(blob,expected_archive=h,**(kw|{'expected_fit_pins':{}}))
        z,zh=seal(b,expected_owner=q);rr=restore(z,expected_archive=zh,**(kw|{'expected_owner':q}));self.assertIsNone(rr.matrix(expected_pin=q));self.assertEqual(seal(rr,expected_owner=q),(z,zh))
