import unittest
from hashlib import sha256
import numpy as np
from ziwago.core import harmonic_microzones as h
from .harmonic_address_palette import HarmonicAddressPalette
class TestAddressPalette(unittest.TestCase):
    def test_exact_packed_raw_restore_and_queries(self):
        rng=np.random.default_rng(410);B=np.argsort(rng.random((64,8,256)),axis=-1)[...,:5].astype(np.uint8);B[:,0]=B[0,0];B[:,1]=B[np.arange(64)%3,1];ids=tuple(map(int,rng.permutation(np.arange(64)+17)));t=h.NativeMicrozoneTable(ids,B,h.encode(B));o=HarmonicAddressPalette(t,source_generation='a'*64);blob,p,address=o.seal()
        self.assertEqual(o.stats()[0][:3],(1,1,0));self.assertEqual(o.stats()[1][:3],(1,3,2));self.assertTrue(any(x[0]==0 for x in o.stats()))
        r=HarmonicAddressPalette.restore(blob,expected_archive=p,expected_source='a'*64,expected_address=address);order=np.argsort(ids);ix=np.array([9,0,63,9]);i,b=r.read(ix,expected_archive=p,expected_source='a'*64);np.testing.assert_array_equal(b,np.sort(B[order][ix],axis=-1));np.testing.assert_array_equal(i,np.asarray(ids)[order][ix])
        for dtype in (np.float32,np.float64):np.testing.assert_array_equal(r.coordinates(dtype=dtype,expected_archive=p,expected_source='a'*64),h.encode(B[order],dtype=dtype))
        with self.assertRaises(ValueError):r.read(ix,expected_archive=p,expected_source='b'*64)
        bad=blob[:-1]+bytes([blob[-1]^1])
        with self.assertRaises(ValueError):HarmonicAddressPalette.restore(bad,expected_archive=sha256(bad).hexdigest(),expected_source='a'*64,expected_address=address)
    def test_bounds_and_empty_rows(self):
        B=np.tile(np.arange(5,dtype=np.uint8),(3,8,1));o=HarmonicAddressPalette(h.NativeMicrozoneTable((0,1,2),B,h.encode(B)),source_generation='a'*64);blob,p,a=o.seal();r=HarmonicAddressPalette.restore(blob,expected_archive=p,expected_source='a'*64,expected_address=a)
        self.assertEqual(r.read(np.array([],dtype=int),expected_archive=p,expected_source='a'*64)[1].shape,(0,8,5))
        with self.assertRaises(ValueError):r.read([-1],expected_archive=p,expected_source='a'*64)
