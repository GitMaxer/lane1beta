import unittest
from dataclasses import replace
import numpy as np
from ziwago.core import harmonic_microzones as h
from .harmonic_address_palette import HarmonicAddressPalette
from .harmonic_palette_postings import HarmonicPalettePostings
class TestPalettePostings(unittest.TestCase):
    def test_exact_mixed_blocks_and_aliases(self):
        rng=np.random.default_rng(411);B=np.argsort(rng.random((64,8,256)),axis=-1)[...,:5].astype(np.uint8);B[:,0]=B[0,0];B[:,1]=B[np.arange(64)%3,1];B[1]=B[0];ids=tuple(map(int,rng.permutation(np.arange(64)+17)));p=HarmonicAddressPalette(h.NativeMicrozoneTable(ids,B,h.encode(B)),source_generation='a'*64);blob,archive,address=p.seal();cold=HarmonicAddressPalette.restore(blob,expected_archive=archive,expected_address=address,expected_source='a'*64);o=HarmonicPalettePostings(cold,expected_archive=archive,expected_address=address,expected_source='a'*64);policy=dict(expected_index=o.pin(),expected_source='a'*64,expected_archive=archive);order=np.argsort(ids)
        for q in B[:10]:
            exact=h.sparse_overlap(q,B[order]).sum(-1);np.testing.assert_array_equal(o.scores(q,**policy),exact);r=o.topk(q,5,**policy);ii=np.lexsort((np.asarray(ids)[order],-exact))[:5];self.assertEqual(r.token_ids,tuple(np.asarray(ids)[order][ii]));self.assertTrue(o.verify(r,q,**policy));self.assertFalse(o.verify(replace(r,execution_permitted=0),q,**policy))
        with self.assertRaises(ValueError):o.scores(B[0],expected_index=o.pin(),expected_source='b'*64,expected_archive=archive)
