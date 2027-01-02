import importlib.util,unittest
from dataclasses import replace
import numpy as np
from .taxonomy_lineage_geometry import LineageGeometry,MODES,META_WIDTH
from .taxonomy_prefix_batch import encode_prefix_batch
from .lineage_precision_certificate import (CODECS,PrecisionCode,_prefix_digest,norm_upper,difference_norm_upper,rounding_cell_radius,relative_noise_radius,screen_bounds,IntervalVerifier,certify_supplied_list,certify_pinned_receipts)

HAS_IV=importlib.util.find_spec('mpmath') is not None


def chart(mode='hyperbolic_nested_rotor',width=64):
    v=1. if mode=='euclidean_prefix_sum' else .1 if mode=='euclidean_rank_slots' else 1.3
    return LineageGeometry(mode,v,width,9,np.ones(META_WIDTH),'a'*64)


def line(i=0):return ('d__a','p__p','c__c','o__o','f__f','g__g',f's__s{i}')


class PrecisionReceiptTests(unittest.TestCase):
    def test_rounding_cells_and_exact_dyadic_difference(self):
        r=np.random.default_rng(42);x=r.normal(size=64);x[:6]=[0.,2**-30,-2**-30,2**-24,-2**-24,1.]
        for c in CODECS:
            y=x.astype(CODECS[c]);e=rounding_cell_radius(y,c);actual=difference_norm_upper(x,y.astype(np.float64));self.assertLessEqual(actual,e)
        self.assertEqual(norm_upper(np.zeros(16)),0.);self.assertEqual(difference_norm_upper(x,x),0.)
        self.assertGreaterEqual(norm_upper(x),np.linalg.norm(x));self.assertGreaterEqual(difference_norm_upper(x,-x),np.linalg.norm(x*2))
        with self.assertRaises(ValueError):rounding_cell_radius(np.full(16,np.inf),'fp16')
        with self.assertRaises(ValueError):relative_noise_radius(x,np.nan)
        y=x+.01*np.linalg.norm(x)*np.ones(64)/8;self.assertLessEqual(difference_norm_upper(x,y),relative_noise_radius(y,.01))

    def test_receipt_pins_and_immutable_payload(self):
        m=chart();source='b'*64;p=line();r=PrecisionCode.from_prefix(m,p,source,'fp32');v,e=r.verify_current(source_version=source,chart_digest=m.state_digest,prefix_digest=_prefix_digest(p,source),expected_digest=r.digest)
        self.assertLessEqual(difference_norm_upper(m.encode(p),v),e);self.assertEqual(r.logical_transport_bytes,64*4+131);self.assertEqual(len(r.payload),64*4)
        for key,val in (('source_version','c'*64),('chart_digest','d'*64),('prefix_digest','e'*64),('expected_digest','f'*64)):
            kw=dict(source_version=source,chart_digest=m.state_digest,prefix_digest=r.prefix_digest,expected_digest=r.digest);kw[key]=val
            with self.assertRaises(ValueError):r.verify_current(**kw)
        a=bytearray(r.payload);a[0]^=1;s=replace(r,payload=bytes(a));self.assertNotEqual(s.digest,r.digest)
        with self.assertRaises(ValueError):s.verify_current(source_version=source,chart_digest=m.state_digest,prefix_digest=r.prefix_digest,expected_digest=r.digest)
        with self.assertRaises(ValueError):replace(r,payload=r.payload[:-1])

    def test_exact_ephemeral_batch_all_modes(self):
        ps=[line(),line(3)[:5],line(4),line(),line(4)[:2]]
        for mode in MODES:
            for w in (16,64,256):
                m=chart(mode,w);b=encode_prefix_batch(m,ps);np.testing.assert_array_equal(b.codes,m.encode_many(ps));self.assertEqual(b.output_numeric_bytes,len(ps)*w*8);self.assertEqual(b.intermediate_numeric_bytes,b.unique_literal_slices*w*8);self.assertLess(b.actual_hash_calls,b.direct_hash_calls)
        with self.assertRaises(ValueError):encode_prefix_batch(chart(),[])

    def test_screen_refuses_unsupported_radius(self):
        m=chart();a=np.ones((1,64))*10.;b=np.zeros_like(a);s=screen_bounds(m,a,b,np.zeros(1),np.zeros(1));self.assertTrue(s.invalid[0]);self.assertEqual(s.upper[0],np.inf)
        with self.assertRaises(ValueError):screen_bounds(m,a,b,np.array([-1.]),np.zeros(1))


@unittest.skipUnless(HAS_IV,'detached precision verifier requires mpmath')
class IntervalCertificateTests(unittest.TestCase):
    def test_exact_and_perturbed_random_bounds(self):
        rng=np.random.default_rng(7);iv=IntervalVerifier()
        for mode in MODES:
            m=chart(mode,16)
            for i in range(24):
                x=rng.normal(size=16);y=rng.normal(size=16);x*=rng.uniform(0.,8.5)/np.linalg.norm(x);y*=rng.uniform(0.,8.5)/np.linalg.norm(y)
                if i%6==0:y=x.copy()
                if i%7==0:x*=0.
                dx=.01 if i%5 else .1;dy=.03 if i%4 else .2
                a=rng.normal(size=16);a*=dx*rng.uniform(0,1)/np.linalg.norm(a);b=rng.normal(size=16);b*=dy*rng.uniform(0,1)/np.linalg.norm(b);qx=x+a;qy=y+b
                lo,hi=iv.distance_bound(m,qx,qy,dx,dy);score=m.score_distance(x[None,:],y[None,:])[0];tol=5e-10*(1+abs(score));self.assertLessEqual(lo-tol,score);self.assertGreaterEqual(hi+tol,score)
                lo,hi=iv.distance_bound(m,x,y,0.,0.);self.assertLessEqual(lo-tol,score);self.assertGreaterEqual(hi+tol,score)
        self.assertGreater(iv.peak_prepared_entries,0);iv.clear();self.assertEqual(len(iv._prepared),0)

    def test_pinned_receipt_numeric_ranking(self):
        m=chart();source='b'*64;ps=[line(),line()[:6],('d__a','p__x','c__x','o__x','f__x','g__x')];rs=[PrecisionCode.from_prefix(m,p,source,c) for p,c in zip(ps,('fp32','fp16','fp64'))];kw=dict(expected_source_version=source,expected_prefix_digests=[r.prefix_digest for r in rs],expected_receipt_digests=[r.digest for r in rs]);result=certify_pinned_receipts(m,rs[0],rs[1:],**kw);self.assertEqual(result.status,'CERTIFIED_NUMERIC_WINNER');self.assertEqual(result.winner_index,0)
        with self.assertRaises(ValueError):certify_pinned_receipts(m,rs[0],rs[1:],**dict(kw,expected_source_version='c'*64))
        with self.assertRaises(ValueError):certify_pinned_receipts(m,rs[0],rs[1:][::-1],**kw)
        with self.assertRaises(ValueError):certify_pinned_receipts(m,rs[0],rs[1:],**dict(kw,expected_receipt_digests=kw['expected_receipt_digests'][:-1]))

    def test_unique_winner_cert_and_abstention(self):
        m=chart();q=m.encode(line());cand=np.stack([m.encode(line()[:6]),m.encode(('d__a','p__x','c__x','o__x','f__x','g__x'))]);iv=IntervalVerifier()
        j,screen,b=certify_supplied_list(m,q,cand,0.,np.zeros(2),verifier=iv);self.assertEqual(j,0);self.assertTrue(screen);self.assertIsNotNone(b)
        class BroadVerifier:
            def distance_bound(self,*args):return (0.,100.)
        j,screen,_=certify_supplied_list(m,q,cand,0.,np.zeros(2),verifier=BroadVerifier());self.assertIsNone(j);self.assertTrue(screen) # screen alone cannot authorize.
        # Equal candidate coordinates cannot be distinguished; source exact ties
        # are not broken by certificate.
        dup=np.stack([cand[0],cand[0]]);j,screen,b=certify_supplied_list(m,q,dup,0.,np.zeros(2),verifier=iv);self.assertIsNone(j)
        j,_,_=certify_supplied_list(m,q,cand,10.,np.zeros(2),verifier=iv);self.assertIsNone(j)
        with self.assertRaises(ValueError):iv.distance_bound(m,np.ones(64)*10.,cand[0],0.,0.)
        x=np.zeros(64);x[0]=11.9
        with self.assertRaises(ValueError):iv.distance_bound(m,x,cand[0],.2,0.)
        # Deep, nearly coincident source directions after FP16 rounding: any
        # certificate must preserve the exact source's unique own-code winner.
        pair=np.stack([m.encode(line()),m.encode(line(1))]);raw=pair.astype(np.float16);error=np.array([rounding_cell_radius(x,'fp16') for x in raw]);j,_,_=certify_supplied_list(m,raw[0],raw,error[0],error,verifier=iv);self.assertIn(j,(0,None))

if __name__=='__main__':unittest.main()
