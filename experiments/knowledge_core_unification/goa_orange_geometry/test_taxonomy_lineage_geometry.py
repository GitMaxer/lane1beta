import unittest
from unittest.mock import patch
import numpy as np
from .taxonomy_lineage_geometry import (MODES,WIDTHS,VARIANTS,META_WIDTH,checked_prefix,lcp,rank_steps,fit_chart,pair_arrays,LineageGeometry,audit_fingerprints,fingerprint_code,fingerprint_distance,_slots)
from .benchmark_taxonomy_lineage_geometry import split_lineages,sampled_inventory,fingerprint_eval
from .benchmark_taxonomy_lineage_noise import NoiseChart
from .benchmark_taxonomy_lineage_product import ProductChart


def lineage(family=0,genus=0,species=0,order=0,phylum=0):return ('d__domain',f'p__p{phylum}',f'c__c{phylum}',f'o__o{order}',f'f__f{family}',f'g__g{genus}',f's__s{species}')


class TaxonomyGeometryTests(unittest.TestCase):
    def test_explicit_rank_and_fingerprint(self):
        a=lineage();b=lineage(species=1);c=lineage(family=1,genus=1,species=2)
        self.assertEqual(lcp(a,b),6);self.assertEqual(rank_steps(a,b),2);self.assertEqual(rank_steps(a[:4],a),3);self.assertEqual(lcp(a,c),4)
        with self.assertRaises(ValueError):checked_prefix(('d__domain','g__wrong-rank'))
        with self.assertRaises(ValueError):checked_prefix(('d__domain','p__'))
        self.assertEqual(audit_fingerprints([a,b,c]),11)
        pairs=[(a,b),(a,c),(a[:4],a),(a,b[:3]),(a,a)]
        for w in WIDTHS:
            x=np.stack([fingerprint_code(a,w) for a,b in pairs]);y=np.stack([fingerprint_code(b,w) for a,b in pairs]);np.testing.assert_array_equal(fingerprint_distance(x,y),[rank_steps(a,b) for a,b in pairs]);self.assertEqual(x[0].nbytes,w*8)
            with self.assertRaises(ValueError):fingerprint_distance(x.astype(float),y)
            z=x.copy();z[0,8]=1
            with self.assertRaises(ValueError):fingerprint_distance(z,y)
        with patch('experiments.knowledge_core_unification.goa_orange_geometry.taxonomy_lineage_geometry.prefix_fingerprint',return_value=1):
            with self.assertRaises(ValueError):audit_fingerprints([a,b])

    def test_same_width_and_finite_deterministic_geometry(self):
        a=lineage();b=lineage(species=1);c=lineage(family=1,genus=1,species=2);d=lineage(order=1,phylum=1,species=3)
        pairs=[(a,b),(a,c),(c,d),(a[:2],a),(a[:5],a),(d[:3],d),(a,b[:3]),(a,a)]
        for width in WIDTHS:
            for m in MODES:
                with self.subTest(width=width,mode=m):
                    v=VARIANTS[m][1];x=fit_chart(pairs,m,v,width,9,'a'*64);y=fit_chart(pairs,m,v,width,9,'a'*64)
                    self.assertEqual(x.state_digest,y.state_digest);self.assertEqual(x.code_numeric_bytes,width*8);self.assertEqual(x.metadata_numeric_bytes,META_WIDTH*8)
                    aa,bb=pair_arrays(x,pairs);self.assertEqual(aa.shape,(len(pairs),width));s=x.score_distance(aa,bb);np.testing.assert_allclose(s,x.score_distance(bb,aa),atol=2e-13,rtol=0);self.assertEqual(s[-1],0);self.assertTrue(np.all(s>=0));self.assertTrue(np.all(np.isfinite(s)))
                    with self.assertRaises(ValueError):x.metadata.flags.writeable=True
                    with self.assertRaises(ValueError):x.score_distance(aa*np.nan,bb)

    def test_matched_rotor_and_local_prefix_update(self):
        a=lineage();b=lineage(species=1);m=np.ones(META_WIDTH);h=LineageGeometry('hyperbolic_nested_rotor',.9,64,3,m,'a'*64);e=LineageGeometry('euclidean_nested_rotor',.9,64,3,m,'a'*64)
        np.testing.assert_array_equal(h.encode(a),e.encode(a));np.testing.assert_array_equal(h.encode(a[:6]),h.encode(b[:6]));self.assertAlmostEqual(np.linalg.norm(h.encode(a)),.9*7)
        u=h.encode(a[:6]);v=h.encode(a);expected=np.sqrt(2)*np.exp(-.9*6);theta=np.arccos(np.clip(u@v/(np.linalg.norm(u)*np.linalg.norm(v)),-1.,1.));self.assertAlmostEqual(theta,expected,places=11)
        slots=LineageGeometry('euclidean_rank_slots',.1,64,3,m,'a'*64);j=_slots(64)[6];np.testing.assert_array_equal(slots.encode(a)[:j],slots.encode(b)[:j]);np.testing.assert_array_equal(slots.encode(a[:6]),slots.encode(b[:6]));self.assertEqual(np.count_nonzero(slots.encode(a[:6])[j:]),0)

    def test_positive_product_metric(self):
        m=np.ones(META_WIDTH);m[:2]=[.3,.7];m[9]=1.2;base=LineageGeometry('mixed_rotor_slots',.9,64,3,m,'a'*64);p=ProductChart(base)
        a,b,c=p.encode_many([lineage(),lineage(species=1),lineage(family=1,genus=1,species=2)])
        def d(x,y):return float(p.score_distance(x[None,:],y[None,:])[0])
        self.assertEqual(d(a,a),0.);self.assertAlmostEqual(d(a,b),d(b,a));self.assertLessEqual(d(a,c),d(a,b)+d(b,c)+1e-12)
        m[:2]=[0.,1.]
        with self.assertRaises(ValueError):ProductChart(LineageGeometry('mixed_rotor_slots',.9,64,3,m,'a'*64))

    def test_relative_noise_exact_replay(self):
        a=lineage();b=lineage(species=1);m=LineageGeometry('hyperbolic_nested_rotor',.9,64,3,np.ones(META_WIDTH),'a'*64)
        base=m.encode_many([a,b,a]);np.testing.assert_array_equal(NoiseChart(m,0.).encode_many([a,b,a]),base)
        x=NoiseChart(m,.05).encode_many([a,b,a]);np.testing.assert_array_equal(x,NoiseChart(m,.05).encode_many([a,b,a]));np.testing.assert_array_equal(x[0],x[2]);np.testing.assert_allclose(np.linalg.norm(x-base,axis=1),.05*np.linalg.norm(base,axis=1),atol=1e-14,rtol=0)

    def test_disjoint_sampling_and_exact_retrieval(self):
        ls=tuple(lineage(family=i//4,genus=i//2,species=i,order=(i//12),phylum=(i//24)) for i in range(120));parts=split_lineages(ls,5,10)
        for i,a in enumerate(parts):
            for b in parts[:i]:self.assertFalse({x[:5] for x in a}&{x[:5] for x in b})
        a=sampled_inventory(parts[0],'b'*64,5,9,pair_cap=3,ancestor_cap=10,query_cap=4);b=sampled_inventory(parts[0],'b'*64,5,9,pair_cap=3,ancestor_cap=10,query_cap=4)
        self.assertEqual(a.sha,b.sha);self.assertEqual(len(set(a.pairs)),len(a.pairs));self.assertEqual(fingerprint_eval(a,16)['retrieval']['top1'],len(a.candidates));self.assertEqual(fingerprint_eval(a,16)['pair']['rmse'],0.)
        for q,cs,p in a.candidates:self.assertEqual(cs[p],q[:len(cs[p])]);self.assertEqual(len(cs),len(set(cs)))

if __name__=='__main__':unittest.main()
