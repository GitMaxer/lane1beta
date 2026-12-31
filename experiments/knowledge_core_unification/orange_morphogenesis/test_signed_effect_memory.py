import unittest
import numpy as np
from .signed_effect_memory import observe,SignedEffectMemory
class SignedEffectMemoryTests(unittest.TestCase):
    def test_exact_source_lifecycle_and_atomicity(self):
        rng=np.random.default_rng(42);m=SignedEffectMemory(64,'a'*64)
        obs=[observe(str(i),f'{i:064x}',rng.normal(size=(1+i%4,64)),rng.normal(size=3),width=64) for i in range(12)]
        p=m.transaction(expected=m.pin(),add=obs[:8]);cue=rng.normal(size=64);r=m.query(cue,expected=p,expected_encoder='a'*64)
        self.assertIsNotNone(r)
        self.assertIsNotNone(m.resolve(r,cue,expected=p,expected_encoder='a'*64,expected_receipt=r.digest()))
        with self.assertRaises(ValueError):m.transaction(expected=p,retire=((obs[0].source,obs[0].source_pin),),add=(obs[1],))
        self.assertEqual(p,m.pin())
        p2=m.transaction(expected=p,retire=((obs[0].source,obs[0].source_pin),),add=(obs[8],))
        self.assertIsNone(m.resolve(r,cue,expected=p2,expected_encoder='a'*64,expected_receipt=r.digest()))
        d=m.diagnostics();self.assertLess(d['weight_error'],1e-12);self.assertLess(d['inverse_residual'],1e-12)
        with self.assertRaises(ValueError):m.transaction(expected=p,add=(obs[9],))
        # Remove every source from the current inventory, exact return to zero.
        rest=obs[1:9];p3=m.transaction(expected=p2,retire=tuple((o.source,o.source_pin) for o in rest))
        self.assertIsNone(m.query(cue,expected=p3,expected_encoder='a'*64))
        self.assertLess(m.diagnostics()['weight_error'],1e-12)
