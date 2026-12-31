import unittest,numpy as np
from hashlib import sha256
from .reliable_chart_delta import principal_delta
from .compact_chart_archive import pack
from .quantized_chart_archive import pack_candidate,unpack_candidate,operator_error,HEADER
class QuantizedArchiveTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(77);self.u,_=np.linalg.qr(rng.normal(size=(47,14)));v,_=np.linalg.qr(rng.normal(size=(47,14)));self.d=principal_delta(self.u,v).select([0,2,4,6]);self.source=sha256(b'external source fixture').hexdigest()
        self.exact=pack(self.d,self.source);self.qual=dict(expected_base=self.u,expected_source_pin=self.source,expected_exact_digest=sha256(self.exact).hexdigest(),epsilon=.02)
    def test_roundtrip_low_rank_certificate(self):
        for bits in (8,16):
            raw,info=pack_candidate(self.exact,bits=bits,**self.qual);q,p=unpack_candidate(raw,self.exact,**self.qual)
            self.assertEqual(raw,pack_candidate(self.exact,bits=bits,**self.qual)[0]);self.assertEqual(info,p)
            P=self.d.project(np.eye(47),self.u);Q=q.project(np.eye(47),self.u)
            self.assertAlmostEqual(info['operator_error'],float(np.linalg.norm(P-Q,ord=2)),places=12)
            np.testing.assert_allclose(Q@Q,Q,atol=2e-12);self.assertAlmostEqual(np.trace(Q),14,places=9)
    def test_reject_stale_modified_resealed_and_missing_exact(self):
        raw,_=pack_candidate(self.exact,bits=8,**self.qual)
        corrupt=bytearray(raw);corrupt[HEADER.size]^=1;corrupt[-32:]=sha256(corrupt[:-32]).digest()
        for bad in (raw[:-1],bytes(corrupt)):
            with self.assertRaises(ValueError):unpack_candidate(bad,self.exact,**self.qual)
        with self.assertRaises(ValueError):unpack_candidate(raw,b'',**self.qual)
        with self.assertRaises(ValueError):unpack_candidate(raw,self.exact,**dict(self.qual,expected_source_pin='0'*64))
        with self.assertRaises(ValueError):unpack_candidate(raw,self.exact,**dict(self.qual,epsilon=0.))
        with self.assertRaises(ValueError):unpack_candidate(raw,self.exact,**dict(self.qual,expected_base=self.u[:,::-1]))
    def test_zero_rank(self):
        ext=pack(self.d.select([]),self.source);qual=dict(self.qual,expected_exact_digest=sha256(ext).hexdigest())
        raw,_=pack_candidate(ext,bits=8,**qual);q,r=unpack_candidate(raw,ext,**qual)
        self.assertEqual(q.rank,0);self.assertEqual(r['operator_error'],0.)
