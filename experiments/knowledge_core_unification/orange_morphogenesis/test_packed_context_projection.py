import unittest
from dataclasses import replace
import numpy as np
from .packed_context_projection import PackedBipolarProjection
from .corpus_context_bank import ContextBank,Packet
from .corpus_source_archive import export_source_archive,restore_source_archive
class TestPackedContext(unittest.TestCase):
    def test_exact_bank_and_source_restore(self):
        rng=np.random.default_rng(42);n=24;keys=rng.normal(size=(n,64));proj=rng.choice((-1.,1.),size=(n,257));p=PackedBipolarProjection.observe(proj);self.assertTrue(p.valid());self.assertEqual(p.nbytes,n*33);self.assertFalse(replace(p,dense_pin='x').valid());self.assertTrue(np.array_equal(p.decode_rows([0,5]),proj[[0,5]]))
        fit=[Packet.observe('fit',[rng.integers(0,n,100)])];support=[Packet.observe(str(i),[rng.integers(0,n,100)])for i in range(4)];a=ContextBank(keys,proj,fit,support,min_sources=2);b=ContextBank(keys,p,fit,support,min_sources=2);self.assertEqual(a.pin(),b.pin());self.assertTrue(np.array_equal(a._fields,b._fields))
        q0=a.revoke('0',expected_pin=a.pin());q1=b.revoke('0',expected_pin=b.pin());self.assertEqual(q0,q1);self.assertTrue(np.array_equal(a._fields,b._fields))
        blob,h=export_source_archive(a,expected_pin=q0);r=restore_source_archive(blob,keys,p,expected_archive=h,expected_owner=q0);self.assertTrue(np.array_equal(a._fields,r._fields));self.assertEqual(a.admit(keys[2],expected_pin=q0),r.admit(keys[2],expected_pin=q0))
