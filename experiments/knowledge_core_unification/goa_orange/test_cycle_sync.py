"""Mismatched explicit overlaps, exact cycle gauge, rank/identity refusal."""
from dataclasses import replace
import unittest
import numpy as np
from .cycle_sync import PairedOverlap,prepare_pairs,fit_spectral,fit_ridge_sync,fit_gpa,fit_family,EDGES


def world(seed=42,d=4,noise=0.):
    rng=np.random.default_rng(seed);W=[np.eye(d)];t=[np.zeros(d)]
    for i in (1,2):W.append(np.linalg.qr(rng.normal(size=(d,d)))[0]@np.diag(np.linspace(.7,1.3,d)));t.append(rng.normal(size=d)*.15)
    def chart(i,L):return L@W[i]+t[i]
    pairs=[]
    for e,(i,j)in enumerate(EDGES):
        L=rng.normal(size=(30,d));x=chart(i,L);y=chart(j,L)+rng.normal(0,noise,L.shape)
        pairs.append(PairedOverlap((i,j),tuple(f'{e}:{k}'for k in range(len(L))),np.repeat(np.arange(5),6),x,y))
    H=rng.normal(size=(20,d));return tuple(pairs),tuple(chart(i,H)for i in range(3))

class CycleSyncTests(unittest.TestCase):
    def test_exact_affine_cycle_and_mismatched_inventory(self):
        p,h=world();prep=prepare_pairs(p);self.assertEqual(prep.inventory_rows,(60,60,60))
        for m in (fit_spectral(prep),fit_ridge_sync(prep,0.)):
            for i,j in ((0,1),(1,2),(2,0),(2,1),(1,0),(0,2)):
                np.testing.assert_allclose(m.predict(i,j,h[i]),h[j],rtol=0,atol=1e-10)
                k=3-i-j;np.testing.assert_allclose(m.predict(k,i,m.predict(j,k,m.predict(i,j,h[i]))),h[i],rtol=0,atol=1e-10)
            self.assertFalse(m.execution_permitted)

    def test_noisy_cycle_closure_vs_independent_maps_and_memory(self):
        p,h=world(noise=.35);pre,models,refused,ms=fit_family(p)
        rd=models['ridge_direct'];drift=np.linalg.norm(rd.predict(2,0,rd.predict(1,2,rd.predict(0,1,h[0])))-h[0]);self.assertGreater(drift,.01)
        for name in ('spectral','gpa','ridge_sync'):
            m=models[name];np.testing.assert_allclose(m.predict(2,0,m.predict(1,2,m.predict(0,1,h[0]))),h[0],rtol=0,atol=1e-9);self.assertLess(m.map_bytes,rd.map_bytes)
        self.assertEqual(models['spectral'].map_bytes,models['gpa'].map_bytes);self.assertEqual(models['spectral'].map_bytes,models['ridge_sync'].map_bytes)

    def test_duplicate_anchor_mismatch_refused_and_exact_dedup(self):
        p,h=world();ab,bc,ac=p
        # First AC anchor is same explicit AB anchor; chart0 coordinates and
        # group exactly same. Dedup chart0 inventory, not extra evidence row.
        ids=(ab.anchors[0],*ac.anchors[1:]);x=ac.left.copy();x[0]=ab.left[0];g=ac.groups.copy();g[0]=ab.groups[0]
        q=(ab,bc,replace(ac,anchors=ids,left=x,groups=g));self.assertEqual(prepare_pairs(q).inventory_rows[0],59)
        x[0]+=1.;bad=(ab,bc,replace(ac,anchors=ids,left=x,groups=g))
        with self.assertRaisesRegex(ValueError,'conflicting coordinates'):prepare_pairs(bad)
        g[0]+=1;bad=(ab,bc,replace(ac,anchors=ids,left=x,groups=g))
        with self.assertRaisesRegex(ValueError,'conflicting witness group'):prepare_pairs(bad)

    def test_unmeasured_local_span_refuses_not_regularized_manufacture(self):
        p,h=world();q=[]
        for e in p:
            a=e.left.copy();b=e.right.copy()
            if e.edge[0]==0:a[:,3]=0
            q.append(replace(e,left=a,right=b))
        with self.assertRaisesRegex(ValueError,'unmeasured local affine span'):prepare_pairs(tuple(q))

    def test_equal_1536_byte_partial_direct_does_not_invent_cycle(self):
        p,h=world(d=8);prep,models,fail,ms=fit_family(p);partial=models['partial_direct'];joint=models['ridge_sync']
        self.assertEqual(partial.map_bytes,joint.map_bytes);self.assertEqual(partial.map_bytes,1536)
        self.assertEqual(partial.unknown_rank(0,1),7);self.assertEqual(partial.overlap(0,1,h[0]).shape,(len(h[0]),1))
        self.assertFalse(hasattr(partial,'predict'));self.assertEqual(partial.diagnostic(0,1,h[0]).shape,h[1].shape)
