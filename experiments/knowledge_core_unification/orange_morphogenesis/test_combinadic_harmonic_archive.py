import unittest
from hashlib import sha256
from math import comb
import numpy as np
from ziwago.core import harmonic_microzones as h
from .harmonic_address_palette import HarmonicAddressPalette
from .combinadic_harmonic_archive import rank_sets,unrank_sets,seal,restore,_WIDTH
class TestCombinadicArchive(unittest.TestCase):
    def test_exact_colex_boundaries(self):
        rows=np.vstack([np.arange(5),np.arange(251,256),np.sort(np.argsort(np.random.default_rng(412).random((1000,256)),axis=-1)[:,:5],axis=-1)]).astype(np.uint8)
        r=rank_sets(rows);self.assertEqual(_WIDTH,34);self.assertEqual(r[0],0);self.assertEqual(r[1],comb(256,5)-1);np.testing.assert_array_equal(rows,unrank_sets(r))
        with self.assertRaises(ValueError):unrank_sets(np.array([comb(256,5)]))
        with self.assertRaises(ValueError):rank_sets(np.zeros((1,5),dtype=int))
    def test_v2_roundtrip_and_trusted_address(self):
        rng=np.random.default_rng(412);B=np.sort(np.argsort(rng.random((64,8,256)),axis=-1)[...,:5],axis=-1).astype(np.uint8);B[:,0]=B[0,0];ids=tuple(map(int,rng.permutation(np.arange(64)+17)));p=HarmonicAddressPalette(h.NativeMicrozoneTable(ids,B,h.encode(B)),source_generation='a'*64);v,arc,a=p.seal();blob,q,s=seal(p,expected_archive=arc,expected_address=a,expected_source='a'*64)
        r=restore(blob,expected_archive=q,expected_address=a,expected_source='a'*64);self.assertEqual(r.seal(),p.seal())
        bad=blob[:-1]+bytes([blob[-1]^1])
        with self.assertRaises(ValueError):restore(bad,expected_archive=sha256(bad).hexdigest(),expected_address=a,expected_source='a'*64)
