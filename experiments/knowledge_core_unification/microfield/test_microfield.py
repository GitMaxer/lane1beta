import dataclasses, unittest
import numpy as np
from experiments.knowledge_core_unification.microfield.geometry import Microfield, fit_attractor, rank_attractors
from experiments.knowledge_core_unification.microfield.read_frame import read_memory,is_current
from experiments.knowledge_core_unification.hmce.geometry import Code
from experiments.knowledge_core_unification.hmce.schema import LABELS,AXES,INDEX,Measure,Profile
from knowledge_core import KnowledgeCore,Cue
from test_knowledge_core import cue,row
from typed_atlas import Atlas,Owner,CategorySpec,ParameterSpec,Span,Source,IdentityWitness,Category,Parameter
from typed_view import TypedKnowledgeView

class GeometryTests(unittest.TestCase):
    def test_roundtrip_and_storage(self):
        r=np.random.default_rng(42);weights={k:r.dirichlet([1.,1.,1.]) for k in LABELS}
        m=Microfield.from_weights(weights)
        self.assertEqual(m.vector.shape,(128,));self.assertEqual(m.known.sum(),64)
        for k,w in weights.items():np.testing.assert_allclose(m.weights(k),w,rtol=0,atol=2e-15)
        with self.assertRaises(ValueError):m.points.flags.writeable=True
        with self.assertRaises(ValueError):m.known.flags.writeable=True
        with self.assertRaises(ValueError):m.vector.flags.writeable=True

    def test_same_scalar_different_orientation_missing(self):
        a=Microfield.from_weights({'hub':(.5,0,.5)});b=Microfield.from_weights({'hub':(0,1,0)})
        self.assertNotEqual(a.distance(b)[0],0)
        m=Microfield.from_weights({'hub':(1/3,1/3,1/3)});u=Microfield.from_profile(Profile())
        self.assertTrue(m.known[INDEX['hub']]);self.assertFalse(u.known[INDEX['hub']]);self.assertIsNone(u.weights('hub'))
        self.assertEqual(m.distance(u),(None,0.,0));self.assertEqual(u.distance(m),(None,0.,0))
        self.assertIsNotNone(m.weights('hub'))
        n=Microfield.from_profile(Profile({'hub':.5}));self.assertEqual(n.weights('hub'),(0.,1.,0.))

    def test_input_validation(self):
        for bad in ((-1,1,1),(0,0,.2),(0,np.nan,1),(0,0,2),(True,False,True),('0','1','0')):
            with self.assertRaises(ValueError):Microfield.from_weights({'hub':bad})
        with self.assertRaises(ValueError):Microfield.from_weights({'made_up':(0,1,0)})
        with self.assertRaises(ValueError):Microfield(np.ones((64,2)),np.zeros(64,dtype=bool))
        with self.assertRaises(ValueError):Microfield(np.ones((64,2)),np.ones(64,dtype=bool))
        with self.assertRaises(ValueError):Microfield(np.zeros((64,2)),np.ones(64))
        with self.assertRaises(ValueError):Microfield(np.full((64,2),1e300),np.ones(64,dtype=bool))

    def test_group_balanced_and_threshold(self):
        pos=Microfield.from_profile(Profile({'hub':1.,'bridge':1.}));neg=Microfield.from_profile(Profile({'hub':0.}))
        a=fit_attractor('a',[('g1',pos),('g2',neg)])
        b=fit_attractor('a',[('g1',pos)]*20+[('g2',neg)])
        np.testing.assert_array_equal(a.field.points,b.field.points);np.testing.assert_array_equal(a.support,b.support)
        np.testing.assert_allclose(a.field.weights('hub'),(.5,0,.5),atol=1e-14)
        self.assertIsNone(a.field.weights('bridge'));self.assertEqual(a.support[INDEX['bridge']],1)
        self.assertEqual(a.support[INDEX['hub']],2)
        rev=fit_attractor('a',[('g2',neg),('g1',pos)])
        np.testing.assert_array_equal(a.field.points,rev.field.points)
        with self.assertRaises(ValueError):fit_attractor('s',[('g1',pos)],min_groups=True)

    def test_query_coverage_and_no_overlap(self):
        a=Microfield.from_profile(Profile({'hub':1.,'bridge':0.}))
        bank=(fit_attractor('partial',[('x',Microfield.from_profile(Profile({'hub':1.}))),('y',Microfield.from_profile(Profile({'hub':1.})))]),fit_attractor('full',[('x',a),('y',a)]))
        r=rank_attractors(a,bank);self.assertEqual(r[0],('full',1.,0.,2));self.assertEqual(r[1][1],.5)
        self.assertEqual(rank_attractors(Microfield.from_profile(Profile()),bank),())
        with self.assertRaises(ValueError):rank_attractors(a,[bank[0],bank[0]])


def fixture(seed):
    r=np.random.default_rng(seed);v=r.normal(size=64);k=KnowledgeCore()
    for i in ('agent','attribute','target','other'):k.add_anchor(i,v)
    row(k,'s','occ',('agent','attribute','target'));q=(cue(k,'s','agent','agent'),)
    o=Owner(f'micro{seed}');a=Atlas(o,categories=(CategorySpec('topology'),),parameters=(ParameterSpec('duration','float64','ms',0.,1000.),ParameterSpec('measure','float64','kg',0.,10.)))
    t=a.mint(o,'target');other=a.mint(o,'other');bridge=TypedKnowledgeView(k,a,o)
    def record(target,sid,rev,fields=(),cats=(),prior=None):
        parts=[b'x'];spans=[];p=2
        for label,value,unit in fields:
            tok=f'{label}:{value}:{unit}'.encode();parts.append(tok);spans.append(Parameter(target,label,unit,float(value),float(value),Span(p,p+len(tok),tok)));p+=len(tok)+1
        for label,present in cats:
            tok=f'{label}:{present}'.encode();parts.append(tok);spans.append(Category(target,'topology',label,present,Span(p,p+len(tok),tok)));p+=len(tok)+1
        return a.register(o,Source(sid,rev,sid,b' '.join(parts),(IdentityWitness(target,Span(0,1,b'x')),),tuple(spans)),expected_prior=prior)
    pin=record(t,'identity',0);bridge.bind('target',t,pin)
    return k,q,o,a,t,other,bridge,record,pin

class ReadTests(unittest.TestCase):
    def test_counterfactual_worlds(self):
        for seed in (4057,4813,5021,5023,5029,5039,5051,5059):
            with self.subTest(seed=seed):
                k,q,o,a,t,other,b,rec,ident=fixture(seed);base=float(seed%100+10);new=base+10
                x=Code(k.anchors.code('target'),Profile({'hub':1.},duration=Measure(base,'ms')))
                y=Code(k.anchors.code('target'),Profile({'hub':1.},duration=Measure(new,'ms')))
                np.testing.assert_array_equal(x.compact(),y.compact());self.assertNotEqual(x.match(x).state,x.match(y).state)
                address=k.anchors.digest('target')
                p=rec(t,'a',0,[('duration',base,'ms')]);q2=rec(t,'b',0,[('duration',base,'ms')]);rec(t,'u1',0,[('measure',2,'kg')]);rec(t,'u2',0,[('measure',2,'kg')])
                def read(short=('other',)):
                    return read_memory(b,'s',q,'object',parameters=('duration','measure'),shortlist=short)
                f=read();self.assertEqual(f.identity,'target');self.assertFalse(f.checked_shortlist_hit);self.assertTrue(read(('target',)).checked_shortlist_hit)
                self.assertEqual(f.parameters[0].interval,(base,base));self.assertTrue(is_current(b,f,'s',q,'object',parameters=('duration','measure')))
                unrelated=f.parameters[1]
                p=rec(t,'a',1,[('duration',new,'ms')],prior=0);z=read();self.assertEqual(z.parameters[0].status,'conflict');self.assertIsNone(z.parameters[0].interval);self.assertEqual(z.parameters[1],unrelated)
                self.assertFalse(is_current(b,f,'s',q,'object',parameters=('duration','measure')))
                q2=rec(t,'b',1,[('duration',new,'ms')],prior=0);z=read();self.assertEqual(z.parameters[0].interval,(new,new));self.assertEqual(z.parameters[1],unrelated);self.assertEqual(z.anchor_digest,address);self.assertEqual({p[1] for p in z.parameters[0].pins},{1})
                # same value but substituted proof/receipt is not current;
                f2=dataclasses.replace(z,anchor_digest='other');self.assertFalse(is_current(b,f2,'s',q,'object',parameters=('duration','measure')))
                a.revoke(o,p);z=read();self.assertEqual(z.parameters[0].status,'insufficient_evidence');self.assertIsNone(z.parameters[0].interval)
                a.revoke(o,q2);z=read();self.assertEqual(z.parameters[0].status,'unknown');self.assertIsNone(z.parameters[0].interval);self.assertEqual(z.parameters[1],unrelated)
                a.revoke(o,ident);self.assertEqual(read().status,'typed_binding_unavailable')

    def test_categories_conflict_and_unknown_mask(self):
        k,q,o,a,t,other,b,rec,ident=fixture(1)
        rec(t,'c1',0,cats=[('hub',True),('bridge',False)]);rec(t,'c2',0,cats=[('hub',True),('bridge',False)])
        # The second axis may not exist in Atlas but is known in HMCE.
        axes=tuple(AXES);second=next(x for x in axes if x!='topology')
        f=read_memory(b,'s',q,'object',categories=('topology',second));g=f.category_geometry()
        self.assertTrue(g.known[INDEX['hub']]);self.assertEqual(g.weights('hub'),(0.,0.,1.));np.testing.assert_allclose(g.weights('bridge'),(1,0,0),atol=1e-14)
        self.assertIsNone(g.weights(AXES[second][0]));self.assertEqual({c.status for c in f.categories if c.axis==second},{'unknown_schema'})
        pin=rec(t,'bad',0,cats=[('hub',False)]);f2=read_memory(b,'s',q,'object',categories=('topology',second));self.assertIsNone(f2.category_geometry().weights('hub'));self.assertFalse(is_current(b,f,'s',q,'object',categories=('topology',second)))
        a.revoke(o,pin);self.assertTrue(is_current(b,f,'s',q,'object',categories=('topology',second)))

    def test_authority_refusal_and_invalid_inputs(self):
        k,q,o,a,t,other,b,rec,ident=fixture(2)
        forged=(Cue('agent','other',q[0].witnesses,q[0].query_id),)
        f=read_memory(b,'s',forged,'object',shortlist=('target',),parameters=('duration',));self.assertEqual(f.status,'candidate_only');self.assertIsNone(f.identity);self.assertFalse(f.parameters)
        with self.assertRaises(ValueError):read_memory(b,'s',q,'object',min_groups=True)
        with self.assertRaises(ValueError):read_memory(b,'s',q,'object',shortlist=('target','target'))
        with self.assertRaises(ValueError):read_memory(b,'s',q,'object',categories=('unregistered',))

class BenchmarkTests(unittest.TestCase):
    def test_constructed_identifiability(self):
        from experiments.knowledge_core_unification.microfield.benchmark_microfield import run
        for seed in (4057,4813,5021,5023,5029,5039,5051,5059):
            data=run(seed)
            self.assertEqual(data['correct'],data['total'])
            self.assertEqual(data['scalar_unique_correct'],0)
            self.assertEqual(data['scalar_tie_contains_true'],data['scalar_total'])
            self.assertEqual(data['geometry_tie_no_mixture'],data['no_mixture_total'])

class HistoricalFixtureTests(unittest.TestCase):
    def test_separate_fixture_does_not_replace_live_source(self):
        import hashlib,tempfile
        from pathlib import Path
        from unittest.mock import patch
        from experiments.knowledge_core_unification.global_merge import smoke
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);base=root/'experiments'/'core';base.mkdir(parents=True)
            original=root/'ziwago'/'organism'/'flat.py';original.parent.mkdir(parents=True);original.write_bytes(b'changed live')
            target=base/'source'/'main'/'ziwago'/'organism'/'flat.py';target.parent.mkdir(parents=True);target.write_bytes(b'historical')
            expected=hashlib.sha256(b'historical').hexdigest()
            with patch.object(smoke,'ROOT',root),patch.object(smoke,'BASE',base),patch.object(smoke,'HISTORICAL_FLAT_SHA',expected):
                with smoke.pinned_native_fixture(True):
                    self.assertEqual(original.read_bytes(),b'changed live');self.assertEqual(target.read_bytes(),b'historical')
                self.assertTrue(target.is_file())
                target.write_bytes(b'bad')
                with self.assertRaises(RuntimeError):
                    with smoke.pinned_native_fixture(True):pass
                target.unlink()
                with self.assertRaises(RuntimeError):
                    with smoke.pinned_native_fixture(True):pass
    def test_exact_live_fallback_and_fail_closed(self):
        import hashlib,tempfile
        from pathlib import Path
        from unittest.mock import patch
        from experiments.knowledge_core_unification.global_merge import smoke
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);base=root/'experiments'/'core';base.mkdir(parents=True)
            original=root/'ziwago'/'organism'/'flat.py';original.parent.mkdir(parents=True);original.write_bytes(b'historical')
            source=base/'source';expected=hashlib.sha256(b'historical').hexdigest()
            with patch.object(smoke,'ROOT',root),patch.object(smoke,'BASE',base),patch.object(smoke,'HISTORICAL_FLAT_SHA',expected):
                with smoke.pinned_native_fixture(True):self.assertTrue(source.is_symlink())
                self.assertFalse(source.exists());self.assertFalse(source.is_symlink())
                original.write_bytes(b'changed')
                with self.assertRaises(RuntimeError):
                    with smoke.pinned_native_fixture(True):pass
