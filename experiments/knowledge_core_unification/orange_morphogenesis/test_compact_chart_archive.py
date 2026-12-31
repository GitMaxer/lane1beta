import unittest,numpy as np
from hashlib import sha256
from struct import pack_into
from .compact_chart_archive import pack,unpack,HEADER
from .reliable_chart_delta import principal_delta
class ChartArchiveTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(77);self.u,_=np.linalg.qr(rng.normal(size=(47,14)));v,_=np.linalg.qr(rng.normal(size=(47,14)));self.delta=principal_delta(self.u,v).select([0,2,4,6]);self.source=sha256(b'current external owner generation').hexdigest()
    def test_exact_determinism(self):
        raw=pack(self.delta,self.source);other=unpack(raw,expected_base=self.u,expected_source_pin=self.source)
        self.assertEqual(raw,pack(other,self.source))
        for name in ('a','w','c','s'):np.testing.assert_array_equal(getattr(other,name),getattr(self.delta,name))
        self.assertEqual(len(raw),HEADER.size+32+8*self.delta.coordinates)
    def test_reject_stale_corrupt_truncated_and_bounded(self):
        raw=pack(self.delta,self.source)
        def read(x,base=self.u,source=self.source):return unpack(x,expected_base=base,expected_source_pin=source)
        for obj in [raw[:-1],raw+b'0',bytes(bytearray(raw[:80])+bytearray([raw[80]^1])+bytearray(raw[81:]))]:
            with self.assertRaises(ValueError):read(obj)
        with self.assertRaises(ValueError):read(raw,source='0'*64)
        with self.assertRaises(ValueError):read(raw,base=self.u[:,::-1])
        alter=bytearray(raw);pack_into('<H',alter,4,65535)
        with self.assertRaises(ValueError):read(bytes(alter))
    def test_zero_rank(self):
        q=self.delta.select([]);raw=pack(q,self.source);v=unpack(raw,expected_base=self.u,expected_source_pin=self.source)
        self.assertEqual(v.rank,0);np.testing.assert_array_equal(v.project(np.eye(47),self.u),q.project(np.eye(47),self.u))
