import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from .compact_hybrid import *
from .compact_hybrid import _hash,_wire,_pack,_unpack,_coordinate,_probe
from .compact_hybrid_benchmark import make,slots_at
from .bound_world import record

class CompactTests(unittest.TestCase):
    def setUp(self):
        self.body,self.states,self.places,self.receipts=make(21203,'entropy',256)
        self.who=list(self.states)
        self.slots=slots_at(self.body,self.who[:3],self.places)
    def test_exact_packed_ordinals_and_source_free_decode(self):
        for geo in GEOMETRY:
            m=CompactPage.capture(self.body,self.slots,256,21203,geo)
            self.assertIsNotNone(m);self.assertEqual(m.recover()[0],'recovered')
            with patch('experiments.knowledge_core_unification.hkb.compact_hybrid.factual',side_effect=AssertionError('source during geometry')):
                found=decode(m.slots,m.width,m.seed,m.geo,m.mode,m.payload)
                self.assertIsNotNone(found)
            self.assertLessEqual(m.allocation()['total'],CompactPage.capture(self.body,self.slots,256,21203,geo,RAW).allocation()['total'])
    def test_source_pins_and_locality(self):
        a=CompactPage.capture(self.body,self.slots,256,21203,'hybrid')
        b=CompactPage.capture(self.body,slots_at(self.body,self.who[6:9],self.places),256,21203,'hybrid')
        self.assertIsNotNone(a);self.assertIsNotNone(b)
        w=self.who[1];state={j:(p[1],p[2],p[0]) for j,p in self.states[w].items()}
        record(self.body,'obs-'+w,w,state,revision=1,place=self.places[w])
        self.assertEqual(a.recover()[0],'source_mismatch');self.assertEqual(b.recover()[0],'recovered')
        for r in self.receipts[self.who[0]]:self.body.revoke(r)
        self.assertEqual(b.recover()[0],'recovered')
    def test_rehashed_payload_is_refused(self):
        for geo in GEOMETRY:
            m=CompactPage.capture(self.body,self.slots,256,21203,geo)
            payload=bytes([m.payload[0]^1])+m.payload[1:]
            self.assertEqual(replace(m,payload=payload).recover()[0],'invalid_seal')
            digest=_hash(_wire(m.owner,m.slots,m.width,m.seed,m.geo,m.mode,payload))
            self.assertEqual(replace(m,payload=payload,seal=digest).recover()[0],'invalid_seal')
    def test_valid_alternate_ordinal_still_fails_source(self):
        m=CompactPage.capture(self.body,self.slots,256,21203,'flat',RAW)
        payload=bytes([m.payload[0]^1])+m.payload[1:]
        digest=_hash(_wire(m.owner,m.slots,m.width,m.seed,m.geo,m.mode,payload))
        forged=replace(m,payload=payload,seal=digest)
        # Deliberately model compromise of trusted in-memory validation.
        object.__setattr__(forged,'_validated',digest)
        self.assertIsNotNone(decode(m.slots,m.width,m.seed,m.geo,m.mode,payload))
        self.assertEqual(forged.recover()[0],'source_mismatch')
    def test_bounded_lossless_decoder(self):
        x=np.arange(128,dtype=float);p=_pack(x,ZIP,1.)
        np.testing.assert_array_equal(x,_unpack(p,128,ZIP,1.))
        for bad in (p+b'extra',p[:-1],zlib.compress(bytes(128*8+1))):
            self.assertIsNone(_unpack(bad,128,ZIP,1.))
    def test_sparse_residual_roundtrip(self):
        x=np.array([.5,.1,1e-6,0.,.3333333333333333,1.]);p=_pack(x,RESIDUAL,1.)
        y=_unpack(p,len(x),RESIDUAL,1.)
        np.testing.assert_allclose(x,y,atol=1e-11,rtol=0.)
        self.assertIsNone(_unpack(p+b'X',len(x),RESIDUAL,1.))
    def test_strict_acquisition_refusal_or_source_exact(self):
        refused=0
        for geo in GEOMETRY:
            for mode in MODES:
                m=CompactPage.capture(self.body,self.slots,256,21203,geo,mode)
                if m is None:refused+=1;continue
                status,found=m.recover();self.assertEqual(status,'recovered')
                for s in self.slots:
                    expected=factual(self.body,_probe(s.key)).paired
                    self.assertEqual([x[:2] for x in found[s.key].rows],[x[:2] for x in expected.rows])
                    np.testing.assert_allclose(values(found[s.key]),values(expected),atol=TOL,rtol=0.)
        self.assertGreater(refused,0)

if __name__=='__main__':unittest.main()
