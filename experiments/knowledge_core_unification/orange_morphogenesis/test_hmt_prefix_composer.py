import unittest,tempfile,json
from pathlib import Path
import numpy as np
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .hmt_prefix_composer import HMTPrefixComposer
class TestHMTPrefixComposer(unittest.TestCase):
    def test_exact_fallback_and_stale(self):
        with tempfile.TemporaryDirectory()as root:
            v,m=Path(root)/'vocab.json',Path(root)/'merges.txt';v.write_text(json.dumps({'a':0,'b':1,'c':2,'ab':3,'abc':4}));m.write_text('#version: 0.2\na b\nab c\n')
            enc=CompositionalVSABPEEncoder(str(v),str(m),n_base=3,seed=408);q=HMTPrefixComposer(enc);ids=(0,1,2,3,4,9,3,4);a=enc.compile_harmonic_microzones(ids);b,s=q.compile(ids);np.testing.assert_array_equal(a.bins,b.bins);np.testing.assert_array_equal(a.coordinates,b.coordinates);self.assertLess(s['prefix_updates'],s['naive_updates'])
            with self.assertRaises(ValueError):b.bins.setflags(write=True)
            enc.bpe_children[4]=(1,2)
            with self.assertRaises(ValueError):q.compile(ids)
