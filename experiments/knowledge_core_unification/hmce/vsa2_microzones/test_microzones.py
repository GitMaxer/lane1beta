import unittest
import numpy as np
from .geometry import Geometry, Typed64, Projection, basis, encode, decode, rebin
from .memory import fit, MemoryBank, readout, live_read
from .benchmark import alias_probe
from ..schema import INDEX
from ...microfield.geometry import Microfield


def matrix(spec,weights,facets=(0,1,2),level=31,reliability=.8):
    k=np.zeros(64,bool);k[list(facets)]=True
    w=np.zeros((64,spec.vertices));w[k]=weights
    return Typed64(spec,np.where(k,level,-1),w,np.where(k,reliability,0.),k)


def prototype(name,m):return fit(name,[('g1',m),('g2',m)])


class GeometryTests(unittest.TestCase):
    def test_roundtrip_nested_and_storage(self):
        for seed in (8311,8317):
            rng=np.random.default_rng(seed)
            for k in (3,5,7):
                for topology in ('simplex','ordinal','regional'):
                    with self.subTest(seed=seed,k=k,topology=topology):
                        s=Geometry(k,topology);m=matrix(s,rng.dirichlet(np.ones(k),16),tuple(range(16)),31)
                        b,sc=basis(s);np.testing.assert_allclose(b.T@b,np.eye(k-1),rtol=0,atol=1e-14)
                        np.testing.assert_allclose(b.sum(0),0,atol=1e-14)
                        narrow,wide=encode(m,256),encode(m,512)
                        self.assertEqual(narrow.payload(),wide.narrow().payload());self.assertEqual(len(narrow.payload()),1032);self.assertEqual(len(wide.payload()),2056)
                        for p in (narrow,wide):
                            q=Projection.from_payload(s,p.width,p.payload());self.assertEqual(q.payload(),p.payload())
                            d=decode(q);np.testing.assert_array_equal(d.level,m.level);np.testing.assert_array_equal(d.known,m.known)
                            np.testing.assert_allclose(d.reliability,m.reliability,atol=1e-7)
                            self.assertTrue(np.all(d.occupancy>=0));np.testing.assert_allclose(d.occupancy[d.known].sum(1),1.,atol=1e-14)
                            if p.exact_basis:np.testing.assert_allclose(d.occupancy,m.occupancy,atol=2e-7,rtol=0)
                            with self.assertRaises(ValueError):p.blocks.flags.writeable=True
                            with self.assertRaises(ValueError):m.occupancy.flags.writeable=True
    def test_neutral_is_not_ambiguity_or_unknown(self):
        s=Geometry();a=matrix(s,[.5,0,.5]);b=matrix(s,[0,1,0]);u=matrix(s,[0,1,0],())
        np.testing.assert_array_equal(a.cue64()[0],b.cue64()[0]);np.testing.assert_array_equal(b.cue64()[0],u.cue64()[0]);self.assertNotEqual(a.known.sum(),u.known.sum())
        self.assertNotEqual(encode(a,256).payload(),encode(b,256).payload());self.assertNotEqual(encode(b,256).payload(),encode(u,256).payload())
        self.assertEqual(MemoryBank(s,[prototype('a',a),prototype('b',b)]).route(b).candidate,'b')
    def test_levels_are_independent(self):
        s=Geometry();a=matrix(s,[0,1,0],level=0);b=matrix(s,[0,1,0],level=63)
        np.testing.assert_array_equal(a.cue64()[0],b.cue64()[0]);self.assertNotEqual(encode(a,256).payload(),encode(b,256).payload())
        self.assertEqual(MemoryBank(s,[prototype('a',a),prototype('b',b)]).route(b).candidate,'b')
    def test_reject_malformed(self):
        s=Geometry();a=matrix(s,[0,1,0]);p=encode(a,256)
        with self.assertRaises(ValueError):Geometry(4)
        with self.assertRaises(ValueError):Typed64(s,a.level,a.occupancy+1,a.reliability,a.known)
        with self.assertRaises(ValueError):Typed64(s,a.level,a.occupancy,a.reliability,np.ones(64))
        with self.assertRaises(ValueError):Typed64(s,np.full(64,64),a.occupancy,a.reliability,a.known)
        with self.assertRaises(ValueError):Projection.from_payload(s,256,p.payload()[:-1])
        with self.assertRaises(ValueError):Projection(s,256,np.ones((64,4)),a.known)
        with self.assertRaises(ValueError):encode(a,64)
    def test_bridge_explicit_levels(self):
        f=Microfield.from_weights({'hub':(.5,0,.5),'metaphor':(0,1,0)})
        m=Typed64.from_microfield(f,{'hub':7,'metaphor':31},{'hub':1.,'metaphor':.6})
        np.testing.assert_allclose(m.microfield().points,f.points,atol=1e-14);np.testing.assert_array_equal(m.microfield().known,f.known)
        with self.assertRaises(ValueError):Typed64.from_microfield(f,{'hub':7},{'hub':1.,'metaphor':.6})
        with self.assertRaises(ValueError):Typed64.from_microfield(f,{'hub':True,'metaphor':31},{'hub':1.,'metaphor':.6})
        with self.assertRaises(ValueError):matrix(Geometry(5),[0,0,1,0,0]).microfield()
    def test_matched_source_coarsening_preserves_scalar_and_mask(self):
        rng=np.random.default_rng(8317);m=matrix(Geometry(7),rng.dirichlet(np.ones(7),8),tuple(range(8)))
        for k in (3,5,7):
            t=rebin(m,Geometry(k,'regional'))
            np.testing.assert_array_equal(m.level,t.level);np.testing.assert_array_equal(m.known,t.known)
            np.testing.assert_allclose(m.cue64()[0],t.cue64()[0],atol=1e-7)
        with self.assertRaises(ValueError):rebin(rebin(m,Geometry(3)),Geometry(7))
        p=encode(rebin(m,Geometry(3)),256);bad=p.blocks.copy();bad[m.known,2:]=1.
        with self.assertRaises(ValueError):Projection(p.spec,256,bad,m.known)

    def test_projection_nullspace(self):
        for k in (5,7):
            for t in ('simplex','ordinal','regional'):
                x=alias_probe(Geometry(k,t))
                self.assertLess(x['coarse_max_abs_difference'],1e-7);self.assertGreater(x['fine_max_abs_difference'],.01)
                self.assertEqual(x['coarse_status'],'ambiguous');self.assertEqual(x['fine_candidate'],'a')


class MemoryTests(unittest.TestCase):
    def test_group_balance_and_support(self):
        s=Geometry();a=matrix(s,[1,0,0],(0,1));b=matrix(s,[0,0,1],(0,2))
        p=fit('x',[('g1',a),('g2',b)]);q=fit('x',[('g2',b)]+[('g1',a)]*25)
        np.testing.assert_array_equal(p.matrix.occupancy,q.matrix.occupancy);np.testing.assert_allclose(p.matrix.occupancy[0],[.5,0,.5]);self.assertEqual(tuple(p.support[:3]),(2,1,1));self.assertEqual(tuple(p.matrix.known[:3]),(True,False,False))
    def test_abstention_unknown_and_ties(self):
        s=Geometry();a=matrix(s,[0,1,0]);other=matrix(s,[0,1,0],(30,));b=MemoryBank(s,[prototype('a',a),prototype('z',a)])
        self.assertEqual(b.route(other).status,'no_overlap');self.assertEqual(b.route(a).status,'ambiguous');self.assertIsNone(b.route(a).candidate);self.assertFalse(b.route(a).execution_permitted)
        partial=MemoryBank(s,[prototype('a',matrix(s,[0,1,0],(0,)))])
        self.assertEqual(partial.route(a).status,'insufficient_coverage')
    def test_schema_refusal_and_complete_ties(self):
        s=Geometry(5);a=matrix(s,[0,0,1,0,0]);b=MemoryBank(s,[prototype(str(i),a) for i in range(10)])
        self.assertEqual(b.route(a,top_k=1).fine_count,10);self.assertEqual(b.route(a,top_k=1).status,'ambiguous')
        with self.assertRaises(ValueError):b.route(matrix(Geometry(5,'regional'),[0,0,1,0,0]))
    def test_readout_mask_and_reliability_not_authority(self):
        s=Geometry();a=matrix(s,[0,1,0],(0,1,2));b=matrix(s,[0,1,0],(0,1,9))
        p=readout(a,encode(b,256),active=1);self.assertEqual(int(p.known.sum()),2);self.assertEqual(int(p.sdr64.sum()),2);self.assertEqual(float(p.resonance64[2]),0);self.assertFalse(p.execution_permitted)
        c=matrix(s,[0,1,0],(0,1,9),reliability=0.)
        np.testing.assert_array_equal(p.resonance64,readout(a,encode(c,256)).resonance64)


class LiveReadTests(unittest.TestCase):
    def test_wrong_shortlist_cannot_override_live_identity_and_revision(self):
        # Reuse the repository's native-to-UKC/Atlas contract fixture, not a
        # stand-in resolver. Grounding and source revision remain live.
        from ...microfield.test_microfield import fixture
        from ...microfield.read_frame import is_current
        from knowledge_core import Cue
        k,q,o,a,t,other,b,rec,ident=fixture(8311)
        rec(t,'a',0,[('duration',15,'ms')],cats=[('hub',True)])
        rec(t,'b',0,[('duration',15,'ms')],cats=[('hub',True)])
        s=Geometry();m=matrix(s,[0,1,0]);route=MemoryBank(s,[prototype('other',m)]).route(m)
        self.assertEqual(route.candidate,'other')
        def read(cues=q):return live_read(b,'s',cues,'object',route,categories=('topology',),parameters=('duration',))
        f=read();self.assertEqual(f.identity,'target');self.assertFalse(f.checked_shortlist_hit);self.assertEqual(f.parameters[0].interval,(15.,15.));self.assertFalse(f.execution_permitted)
        obs=Typed64.from_microfield(f.category_geometry(),{'hub':12},{'hub':.8})
        self.assertTrue(obs.known[INDEX['hub']]);self.assertEqual(obs.known.sum(),1)
        rec(t,'a',1,[('duration',25,'ms')],cats=[('hub',False)],prior=0)
        z=read();self.assertEqual(z.parameters[0].status,'conflict');self.assertIsNone(z.parameters[0].interval);self.assertFalse(z.category_geometry().known[INDEX['hub']]);self.assertFalse(is_current(b,f,'s',q,'object',categories=('topology',),parameters=('duration',)))
        forged=(Cue('agent','other',q[0].witnesses,q[0].query_id),)
        refused=read(forged);self.assertIsNone(refused.identity);self.assertFalse(refused.parameters)

if __name__=='__main__':unittest.main()
