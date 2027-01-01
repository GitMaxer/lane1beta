import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from ..hkb.hybrid_erasure_benchmark import make
from ..hkb.hybrid_pages import HybridPage
from ..hkb.compact_hybrid import CompactPage,decode
from ..hkb.superposition import values,_probe
from ..hkb.joint import factual
from ..hkb.bound_world import world,report,HOME
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.benchmark import compare_proposals
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from .walsh import *
from .session import WalshSession

class Tests(unittest.TestCase):
    def test_portable_blocked_triangular(self):
        rng=np.random.default_rng(42)
        for q in (1,15,16,17,31,32,33,96,257):
            a=rng.normal(size=(q,q));g=a@a.T+np.eye(q);l=np.linalg.cholesky(g);b=rng.normal(size=q)
            z=triangular(l,b,'numpy');self.assertLess(np.max(np.abs(g@z-b)),1e-10)
    def test_exact_integer_gram_forward_adjoint(self):
        b,slots,_=make(21903,12);rng=np.random.default_rng(21903)
        for width in (256,512):
            for geo in ('hybrid','bound'):
                p=CompactPage.capture(b,slots,width,21903,geo);self.assertIsNotNone(p)
                l=Layout.from_page(p,True);a=HybridPage(slots,bytes(width*8),geo).design(21903)
                if geo=='hybrid':a=a[l.n:,np.arange(4*l.n)%4!=3]
                g=exact_gram(l,PairCache(1<<20))
                self.assertEqual(g.dtype,np.int16);np.testing.assert_array_equal(np.diag(g),l.rows)
                np.testing.assert_allclose(g.astype(float)/l.rows,a.T@a,atol=1e-13,rtol=0.)
                x=rng.normal(size=l.q);y=rng.normal(size=l.rows)
                np.testing.assert_allclose(l.forward(x),a@x,atol=1e-12,rtol=0.)
                np.testing.assert_allclose(l.adjoint(y),a.T@y,atol=1e-12,rtol=0.)
    def test_exact_pair_cut_update_both_directions(self):
        b,slots,_=make(21907,12);p=CompactPage.capture(b,slots,256,21907,'hybrid');l=Layout.from_page(p,True)
        cache=PairCache(1<<20);signs=l.signs();a=cache.get(l,0,1,signs).copy()
        larger=replace(l,n=l.n+3);z=cache.get(larger,0,1,signs).copy()
        np.testing.assert_array_equal(z,PairCache(0).get(larger,0,1,signs))
        np.testing.assert_array_equal(cache.get(l,0,1,signs),a)
        self.assertEqual(cache.stats['delta_updates'],2);self.assertEqual(cache.stats['delta_rows'],6)
        self.assertEqual(cache.stats['full_fht'],1)
    def test_affine_full_factor_parity_and_no_source(self):
        b,slots,truth=make(21911,15)
        for width in (256,512):
            for geo in ('hybrid','bound'):
                p=CompactPage.capture(b,slots,width,21911,geo)
                if p is None:continue
                for affine in (True,False):
                    c=WalshCache(2<<20,256<<10,32<<20,affine=affine,backend='numpy')
                    with patch('experiments.knowledge_core_unification.hkb.joint.factual',side_effect=AssertionError('source during geometry')):
                        found=walsh_decode(p,c,audit_reference=True)
                        self.assertIsNotNone(found)
                    self.assertTrue(all(_same_field(found[k],truth[k]) for k in found))
                    self.assertEqual(c.stats.get('parity_refused',0),0)
                    self.assertEqual(c.stats.get('fallbacks',0),0)
                    self.assertEqual(c.stats['parity_checks'],1)
    def test_hard_work_refusal_and_zero_cache(self):
        b,slots,_=make(21913,12);p=CompactPage.capture(b,slots,256,21913,'hybrid')
        tiny=WalshCache(0,0,1024,fallback=False)
        self.assertIsNone(walsh_decode(p,tiny));self.assertEqual(tiny.stats['work_refused'],1);self.assertEqual(tiny.bytes,0)
        free=WalshCache(0,0,32<<20,fallback=False)
        self.assertIsNotNone(walsh_decode(p,free));self.assertEqual(free.bytes,0);self.assertEqual(free.pairs.bytes,0)
    def test_cache_integrity_and_bound(self):
        b,slots,_=make(21917,12);p=CompactPage.capture(b,slots,256,21917,'hybrid')
        c=WalshCache(1<<20,32768,32<<20);self.assertIsNotNone(walsh_decode(p,c))
        key=layout_key(p,True);f=c.entries[key]
        c.entries[key]=replace(f,lower=bytes(len(f.lower)))
        self.assertIsNotNone(walsh_decode(p,c));self.assertEqual(c.stats['invalid'],1)
        self.assertLessEqual(c.accounting()['combined_bytes'],c.accounting()['combined_budget'])
    def test_rank_eviction_bounded_and_exact(self):
        b,slots,_=make(21927,15);cache=WalshCache(96<<10,32<<10,32<<20,backend='numpy',replacement='rank')
        for ss in (slots[:6],slots[6:12],slots[:12],slots[:6],slots[3:9],slots[:6]):
            page=CompactPage.capture(b,ss,256,21927,'hybrid')
            if page is None:continue
            f=walsh_decode(page,cache,audit_reference=True);self.assertIsNotNone(f)
            self.assertLessEqual(cache.accounting()['combined_bytes'],128<<10)
            self.assertEqual(len(cache.priorities),len(cache.entries))
        self.assertGreater(cache.stats['factor_builds'],0)
    def test_sole_gate_exact_source_proposal_and_epoch(self):
        w=world(21919,12,reserved=('spare',));g=CompactGate(w.body,CodecPolicy(('sense',),21919,'compact','context',200000,1<<20,128<<10),500000)
        cache=WalshCache(1792<<10,256<<10,32<<20,backend='scipy')
        old=g.issued;s=WalshSession(old,cache);k=(*HOME,'sense','agent','held-1','patient')
        a=s.read_batch((k,))[0][1];b=old.read_batch((k,))[0][1];self.assertTrue(_same_field(a,b))
        route=Route(HOME,'sense','agent','patient',b)
        x=s.propose((route,),top_k=16);y=g.propose((route,),top_k=16)
        compare_proposals(x,y);self.assertEqual(x.request_sha,y.request_sha)
        g.write((Write(report('obs-spare','red','spare',w.states['held-0']),None),))
        self.assertEqual(old.generation,g.issued.generation);self.assertFalse(s.current());self.assertEqual(s.read_batch((k,))[0][0],'stale_or_pending')
        new=WalshSession(g.issued,cache);self.assertEqual(new.read_batch((k,))[0][0],'recovered')
    def test_source_pins_on_geometry_cache_reuse(self):
        w=world(21923,12);g=CompactGate(w.body,CodecPolicy(('sense',),21923,'compact','context',200000,1<<20,128<<10),500000)
        cache=WalshCache(2<<20,256<<10,32<<20,backend='scipy');k=(*HOME,'sense','agent','held-1','patient')
        old=WalshSession(g.issued,cache);before=old.read_batch((k,))[0][1]
        state={i:(p[1],p[2],p[0])for i,p in w.states['held-1'].items()}
        g.write(tuple(Write(report('obs-held-1',gr,'held-1',state,revision=1),0)for gr in ('red','blue')))
        new=WalshSession(g.issued,cache);after=new.read_batch((k,))[0][1]
        self.assertNotEqual(before,after);self.assertFalse(old.current());self.assertGreater(cache.stats['hits'],0)
        state[42 if 42 not in state else 41]=(.2,.3,.5);miss=cache.stats['misses']
        g.write(tuple(Write(report('obs-held-1',gr,'held-1',state,revision=2),1)for gr in ('red','blue')))
        again=WalshSession(g.issued,cache);found=again.read_batch((k,))[0][1]
        self.assertGreater(cache.stats['misses'],miss);self.assertTrue(_same_field(found,factual(w.body,_probe(k)).paired))
if __name__=='__main__':unittest.main()
