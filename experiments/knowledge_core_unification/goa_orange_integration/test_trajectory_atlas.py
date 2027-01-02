import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.test_cross_space import packet,witness
from ..goa_orange.cross_space import RegionSpec,extract,align
from .path_signature import summarize
from .trajectory_atlas import TimedStep,trajectory


def time_world(seed=412,reversed_order=False,missing=False):
    rng=np.random.default_rng(seed);stable=rng.uniform(-.1,.1,(10,4));loop=np.array([[0,0,0,0],[.09,0,0,0],[.09,.09,0,0],[0,.09,0,0],[0,0,0,0]])
    if reversed_order:loop=loop[::-1]
    contexts=tuple(f'time:{k}'for k in range(len(loop)));ids=tuple(f'anchor:{k}'for k in range(10))+('moving',);origins=tuple(f'{c}:observer:{i}'for c in contexts for i in range(len(ids)))
    b=KnowledgeBody(f'trajectory-{seed}',(*ids,*origins),{'loc':('observer','object')});specs=[]
    for t,c in enumerate(contexts):
        x=np.vstack((stable,loop[t]));r,_=np.linalg.qr(rng.normal(size=(4,4)));shift=rng.uniform(-.025,.025,4)
        if t==0:r=np.eye(4);shift=np.zeros(4)
        coords=x@r+shift;qs=[]
        for i,k in enumerate(ids):
            observer=f'{c}:observer:{i}';qs.append(packet(c,observer,time=t+1))
            if k=='moving' and missing and t==2:continue
            for g in range(2):b.write(witness(c,observer,k,coords[i],f'{c}:{i}:{g}',time=t+1,labels=tuple(LABELS[:2])))
        specs.append(RegionSpec(c,'scope',c,t+1,tuple(LABELS[:2]),tuple(qs)))
    atlas=extract(b,tuple(specs));ref=contexts[0];by={p.identity:p.anchor for p in atlas.region(ref).points};fit=tuple(by[k]for k in ids[:7]);cal=tuple(by[k]for k in ids[7:10]);moving=by['moving'];steps=[]
    for i,c in enumerate(contexts):
        m=None if i==0 else align(atlas,c,ref,fit_anchors=fit,validation_anchors=cal,tolerance=1e-8).candidate
        assert i==0 or m is not None
        steps.append(TimedStep(c,moving,m))
    return b,atlas,ref,tuple(steps),loop


class TrajTests(unittest.TestCase):
    def test_order_and_chen_concatenation(self):
        path=np.array([[0.,0.],[1,0],[1,1],[0,1],[0,0]]);p=summarize(path,tuple(range(5)),((0,1),));r=summarize(path[::-1],tuple(range(5)),((0,1),))
        self.assertEqual(p.displacement,r.displacement);self.assertEqual(p.length,r.length);self.assertEqual(p.area,(1.,));self.assertEqual(r.area,(-1.,))
        a=summarize(path[:3],(0,1,2),((0,1),));b=summarize(path[2:],(2,3,4),((0,1),));self.assertEqual(a.then(b),p)
        with self.assertRaises(ValueError):b.then(a)
        with self.assertRaises(ValueError):summarize(path,(0,1,3,2,4),((0,1),))

    def test_actual_hkb_timed_projection_and_lineage(self):
        b,a,ref,s,p=time_world();before=b.dumps();r=trajectory(b,a,ref,s,planes=((0,1),(2,3)));self.assertEqual(r.status,'candidate_only');self.assertEqual(before,b.dumps());self.assertFalse(r.execution_permitted)
        np.testing.assert_allclose([v.coordinate for v in r.points],p,atol=1e-13,rtol=0);self.assertAlmostEqual(r.signature.area[0],.09**2,places=13)
        self.assertEqual([x.time for x in r.points],list(range(1,6)));self.assertTrue(all(x.pins for x in r.points));self.assertIsNotNone(r.points[1].map_digest)
        with self.assertRaises(ValueError):trajectory(b,a,ref,s[::-1],planes=((0,1),(2,3)))
        b.revoke(a.region(s[2].region).point(s[2].anchor).pins[0]);f=trajectory(b,a,ref,s,planes=((0,1),));self.assertIsNone(f.signature);self.assertEqual(f.refused_step,2)

    def test_batched_exact_current_union(self):
        b,a,ref,s,p=time_world();x=trajectory(b,a,ref,s,planes=((0,1),(2,3)));y=trajectory(b,a,ref,s,planes=((0,1),(2,3)),batch_authority=True)
        self.assertEqual(x.points,y.points);self.assertEqual(x.signature,y.signature);self.assertLess(y.hkb_calls,x.hkb_calls)
        self.assertEqual(y.hkb_calls,sum(len(r.receipts)for r in a.regions))
        b.revoke(a.region(s[2].region).point(s[2].anchor).pins[0]);f=trajectory(b,a,ref,s,planes=((0,1),),batch_authority=True);self.assertIsNone(f.signature);self.assertEqual(f.refused_step,2)

    def test_missing_and_fit_leakage(self):
        b,a,ref,s,_=time_world(missing=True);r=trajectory(b,a,ref,s,planes=((0,1),));self.assertEqual(r.status,'unobserved_trajectory_point');self.assertIsNone(r.signature)
        b,a,ref,s,_=time_world();m=s[1].transform;bad=replace(m,fit_anchors=m.fit_anchors+(s[1].anchor,))
        with self.assertRaises(ValueError):trajectory(b,a,ref,(s[0],replace(s[1],transform=bad),*s[2:]),planes=((0,1),))

if __name__=='__main__':unittest.main()
