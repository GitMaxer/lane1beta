import unittest
from itertools import combinations
from hashlib import sha256
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from .body import KnowledgeBody
from .bound_world import world,record,read_packet
from .contract import Query
from .joint import factual
from .superposition import Slot,address,_probe,values
from .hybrid_erasure_codec import (P,BOUND,HYBRID,PARITY,INTERLEAVED,SYSTEMATIC,JOINT,NAMES,Config,PageSeal,parity_matrix,_mod_solve,_wire,direct_positions,encode_page,decode_page)
from .hybrid_erasure_benchmark import make,alt_truth


class ErasureCodecTests(unittest.TestCase):
    def test_exact_finite_field_erasure_capacity(self):
        n=5;r=3;p=parity_matrix(n,r);x=np.array([0,5,21,31,63]);par=p@x%P
        # All 93 masks up to three losses (1+8+28+56), not random sample.
        checked=0
        for m in range(4):
            for lost in combinations(range(n+r),m):
                miss=np.array([i in lost for i in range(n)]);live=np.array([n+i not in lost for i in range(r)])
                sol=_mod_solve(p[live][:,miss],(par[live]-p[live][:,~miss]@x[~miss])%P)
                self.assertIsNotNone(sol);np.testing.assert_array_equal(sol,x[miss]);checked+=1
        self.assertEqual(checked,93)
        miss=np.array([1,1,1,1,0],bool)
        self.assertIsNone(_mod_solve(p[:,miss],(par-p[:,~miss]@x[~miss])%P))

    def test_equal_serialized_bytes_and_single_direct_erasure(self):
        body,slots,truth=make(20801,12)
        allocations=[]
        for mode in NAMES:
            seal,packet=PageSeal.capture(body,slots,256,20801,mode)
            allocations.append(seal.allocation()['total']);damaged=packet.copy();damaged[0]=np.nan
            status,f=seal.recover(damaged)
            self.assertEqual(status,'interference' if mode==HYBRID else 'recovered')
            if f:
                for s in slots:np.testing.assert_allclose(values(f[s.key]),values(truth[s.key]),atol=1e-8)
        self.assertEqual(len(set(allocations)),1)

    def test_interleave_recovers_burst_that_destroys_contiguous_channel(self):
        body,slots,truth=make(20809,12);n=sum(s.mask.bit_count() for s in slots)
        plain,p=PageSeal.capture(body,slots,256,20809,PARITY)
        stripe,q=PageSeal.capture(body,slots,256,20809,INTERLEAVED)
        p[:n+plain.config.parity]=np.nan;q[:n+stripe.config.parity]=np.nan
        self.assertEqual(plain.recover(p)[0],'interference')
        self.assertEqual(stripe.recover(q)[0],'recovered')

    def test_corruption_and_alternate_valid_codeword_rejected(self):
        body,slots,truth=make(20817,12)
        for mode in NAMES:
            seal,packet=PageSeal.capture(body,slots,256,20817,mode)
            bad=packet.copy();bad[0]+=.125
            self.assertEqual(seal.recover(bad)[0],'unmarked_corruption')
            alt=encode_page(slots,seal.config,alt_truth(slots,truth));self.assertIsNotNone(decode_page(slots,seal.config,alt))
            self.assertEqual(seal.recover(alt)[0],'unmarked_corruption')
            alt[-4:]=np.nan
            decoded=decode_page(slots,seal.config,alt)
            self.assertIsNotNone(decoded)
            self.assertEqual(seal.recover(alt)[0],'source_mismatch')

    def test_source_free_geometry_and_no_seal_rehash(self):
        body,slots,truth=make(20821,12);seal,packet=PageSeal.capture(body,slots,256,20821,INTERLEAVED)
        packet[direct_positions(seal.config,48)[0]]=np.nan
        with patch('experiments.knowledge_core_unification.hkb.hybrid_erasure_codec.factual',side_effect=AssertionError('source during geometry')):
            self.assertIsNotNone(decode_page(slots,seal.config,packet))
        fake_hash='0'*64;metadata=sha256(_wire(body,seal.epoch,slots,seal.config,fake_hash)).hexdigest()
        rehashed=replace(seal,signal_hash=fake_hash,metadata_hash=metadata)
        self.assertEqual(rehashed.recover(packet)[0],'invalid_seal')

    def test_affected_and_unaffected_page_isolation_and_source_revocation(self):
        w=world(20827,12);slots=tuple(Slot.from_facts(k,factual(w.body,_probe(k))) for k in sorted(address(Query.parse(q)) for q in w.queries.values()))
        a,pa=PageSeal.capture(w.body,slots[:6],256,20827,INTERLEAVED)
        b,pb=PageSeal.capture(w.body,slots[6:],256,20827,INTERLEAVED)
        bad=pa.copy();bad[0]+=.125
        self.assertEqual(a.recover(bad)[0],'unmarked_corruption')
        self.assertEqual(b.recover(pa)[0],'unmarked_corruption')
        self.assertEqual(b.recover(pb)[0],'recovered')
        pa[:]=np.nan;self.assertEqual(a.recover(pa)[0],'interference')
        self.assertEqual(b.recover(pb)[0],'recovered')
        who=slots[0].key[5]
        for receipt in w.receipts[who]:w.body.revoke(receipt)
        self.assertEqual(a.recover(pa)[0],'stale');self.assertEqual(b.recover(pb)[0],'stale')
        with self.assertRaises(ValueError):PageSeal.capture(w.body,slots[:6],256,20827,INTERLEAVED)

    def test_invalid_packet_and_oversized_numeric_values(self):
        body,slots,_=make(20831,6);seal,v=PageSeal.capture(body,slots,256,20831,INTERLEAVED)
        self.assertEqual(seal.recover(v.astype(np.int64))[0],'invalid_packet')
        self.assertEqual(seal.recover(v[:-1])[0],'invalid_packet')
        x=v.copy();x[0]=np.inf;self.assertEqual(seal.recover(x)[0],'invalid_packet')
        x=v.copy();x[direct_positions(seal.config,24)[0]]=1e300;x[-1]=np.nan
        self.assertEqual(seal.recover(x)[0],'interference')

    def test_pooled_anchored_all_direct_levels_erased(self):
        body,slots,truth=make(20837,6)
        seal,v=PageSeal.capture(body,slots,256,20837,JOINT)
        positions=direct_positions(seal.config,24);self.assertEqual(len(positions),24)
        v[positions]=np.nan
        status,decoded=seal.recover(v)
        self.assertEqual(status,'recovered')
        for s in slots:np.testing.assert_allclose(values(decoded[s.key]),values(truth[s.key]),atol=1e-8)

if __name__=='__main__':unittest.main()
