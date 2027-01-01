"""Pure NumPy transport/admission contracts (not actual-tick evidence)."""
from types import SimpleNamespace
import unittest
import numpy as np
from .native_adapter import contact_mask, matched_addition, digest, l2


class NativeAdapterContracts(unittest.TestCase):
    def setUp(self):
        self.mask=contact_mask(SimpleNamespace(k=7,d=64,mask=np.arange(64)%7))
        self.base=np.linspace(-.9,.9,64,dtype=np.float32)[None,:]
        self.typed=(self.mask*np.linspace(-1.,1.,64)).astype(np.float32)
        self.flat=(self.mask*(np.arange(64)%2*2-1)).astype(np.float32)

    def test_native_ownership(self):
        self.assertEqual(self.mask.shape,(7,64))
        self.assertTrue(np.all(self.mask.sum(0)==1))
        self.assertTrue(np.all(self.mask.sum(1)>0))
        for bad in (np.zeros(64,dtype=np.int64), np.full(64,7), np.ones(64),np.ones((1,64),dtype=int)):
            with self.assertRaises(ValueError):
                contact_mask(SimpleNamespace(k=7,d=64,mask=bad))
        with self.assertRaises(ValueError):
            contact_mask(SimpleNamespace(k=8,d=64,mask=np.arange(64)%8))

    def test_equal_actual_realized_dose_bound(self):
        base_before=digest(self.base)
        results=[]
        for wanted in (self.typed,self.flat):
            y,actual,receipt=matched_addition(self.base,wanted,self.typed,self.flat,self.mask,fraction=.25)
            self.assertTrue(np.array_equal((y-self.base).reshape(64),actual.sum(axis=0)))
            self.assertFalse(bool(np.any(actual[~self.mask])))
            self.assertAlmostEqual(l2(actual),receipt['delivered_norm'],places=9)
            self.assertLessEqual(l2(actual),.25*l2(self.base)+1e-6)
            self.assertEqual(receipt['delivered_contacts'],np.count_nonzero(actual))
            results.append((actual,receipt))
        self.assertAlmostEqual(results[0][1]['delivered_norm'],results[1][1]['delivered_norm'],places=6)
        self.assertFalse(np.array_equal(results[0][0],results[1][0]))
        self.assertEqual(base_before,digest(self.base))

    def test_no_amplification_and_zero_dose(self):
        wanted=self.typed*1e-4
        _,actual,r=matched_addition(self.base,wanted,self.typed,self.flat,self.mask)
        self.assertLessEqual(l2(actual),l2(wanted)+1e-6)
        for base,typed,flat,fraction in ((self.base,0*self.typed,self.flat,.25),
                    (self.base,self.typed,0*self.flat,.25),(self.base,self.typed,self.flat,0.),
                    (0*self.base,self.typed,self.flat,.25)):
            y,actual,r=matched_addition(base,self.typed,typed,flat,self.mask,fraction=fraction)
            self.assertTrue(np.array_equal(y,base))
            self.assertEqual(r['delivered_contacts'],0)
            self.assertEqual(l2(actual),0.)

    def test_strict_admission(self):
        for bad in (np.ones((7,64),np.float32),np.full((7,64),np.nan),np.ones(64)):
            with self.assertRaises(ValueError):
                matched_addition(self.base,bad,self.typed,self.flat,self.mask)
        for bad in (np.zeros((2,64),np.float32),np.zeros((1,64),np.int32), np.full((1,64),np.inf)):
            with self.assertRaises(ValueError):
                matched_addition(bad,self.typed,self.typed,self.flat,self.mask)
        with self.assertRaises(ValueError):
            matched_addition(self.base,self.typed,self.typed,self.flat,self.mask,fraction=.51)
        with self.assertRaises(ValueError):
            matched_addition(self.base,self.typed,self.typed,self.flat,np.ones((7,64),bool))


if __name__=='__main__': unittest.main()
