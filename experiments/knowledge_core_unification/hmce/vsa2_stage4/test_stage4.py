"""Contract tests; actual HKB code pin is fetched read-only by integration run."""
import unittest
from dataclasses import replace
import numpy as np
from .topology import SparseOp,sparse_fit,Memory,Theta,Evidence,W
from .concepts import Span,Branch,interpret,to_hkb_packet,fit,lexical
from .corpus import training_rows,scenes,paired_scenes,multi_scenes
from .benchmark import experiment
from .joint import Basis,bary,phase
from .hkb_fixture import reference
from ..schema import INDEX

class Stage4(unittest.TestCase):
    def test_sparse_exact_and_mask(self):
        a=np.array([[1.,0.,-2.],[0.,3.,0.]])
        s=SparseOp.from_dense(a);x=np.array([2.,3.,4.]);v,k=s.apply(x)
        self.assertTrue(np.allclose(v,a@x));self.assertTrue(k.all())
        v,k=s.apply(x,np.array([True,True,False]));self.assertEqual(tuple(k),(False,True));self.assertEqual(v[0],0)
        self.assertEqual(SparseOp.load(s.payload).payload,s.payload)
        for raw in (s.payload[:-1],b'bad',b'BAD!'+s.payload[4:]):
            with self.assertRaises(ValueError):SparseOp.load(raw)
    def test_sparse_learning(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(80,16));a=np.zeros((8,16))
        for i in range(8):a[i,rng.choice(16,3,replace=False)]=[.8,-.4,.6]
        op=sparse_fit(x,x@a.T,3)
        self.assertLess(float(np.max(abs(op.dense()-a))),1e-6)
    def test_topology_counterfactual(self):
        r=experiment(8311)
        self.assertEqual(r['results']['adaptive']['correct'],192)
        self.assertEqual(r['adaptive_widths'],{'256':96,'512':96,'0':0})
        self.assertEqual(r['missing_fine_complex_refused'],96)
        self.assertEqual(r['composition']['correct'],96)
        self.assertEqual(r['reverse_order']['correct'],0)
        self.assertTrue(r['cold_reopen_exact'])
        self.assertTrue(r['robust_cold_reopen_exact'])
        self.assertTrue(r['robust_conflict_refused'])
        self.assertTrue(r['robust_after_revoke_correct'])
        self.assertEqual(r['stress'][1]['robust_metrics']['correct'],24)
        self.assertEqual(r['stress'][-1]['robust_metrics']['accepted'],0)
        self.assertTrue(r['counterfactual']['protected_exact'])
        self.assertTrue(r['counterfactual']['conflict_refused'])
        self.assertLess(r['bytes']['shared_operator'],r['bytes']['direct_same_info'])
    def test_empty_and_source_gates(self):
        theta=Theta(('r',),(SparseOp.from_dense(np.eye(W)),));m=Memory(theta,('c',))
        x=np.ones(W);k=np.ones(W,bool)
        self.assertEqual(m.read(x,k,'c','r').status,'unqualified_or_unknown')
        self.assertFalse(m.transact([Evidence('c','r','g','s','fit',x,x,'prediction')]))
        a=Evidence('c','r','g','s','fit',x,x);self.assertTrue(m.transact([a]));pin=m.pin
        self.assertFalse(m.transact([replace(a,group='other',source='another')]))
        self.assertFalse(m.transact([replace(a,group='other',y=-x)]));self.assertEqual(m.pin,pin)
        self.assertTrue(m.transact(revokes=[a.pin]));self.assertFalse(m.transact(revokes=[a.pin]))
        raw=m.payload();self.assertEqual(Memory.from_payload(theta,raw).payload(),raw)
        with self.assertRaises(ValueError):Memory.from_payload(theta,raw[:-1])
    def test_lexical_no_label_inputs(self):
        self.assertTrue(np.array_equal(lexical('sample', [1,2]),lexical('sample',[1,2])))
        self.assertFalse(np.array_equal(lexical('sample',[1,2]),lexical('sample',[2,1])))
    def test_group_disjoint_and_new_held(self):
        rr=list(training_rows());self.assertEqual(len(rr),1568)
        f=[r for r in rr if r['split']=='fit'];h=[r for r in rr if r['split']=='held_novel']
        self.assertEqual(len(f),768);self.assertEqual(len(h),256)
        self.assertEqual(len(set(r['text'] for r in rr)),len(rr))
        self.assertFalse({r['group'] for r in f}&{r['group'] for r in h})
        self.assertEqual(len({r['axis'] for r in h}),64)
    def test_factorized_head(self):
        y=np.arange(256);x=np.eye(256)
        p=fit(np.tile(x,(2,1)),np.tile(y,2),[f'g{i}' for i in range(512)],x,y,'test')
        self.assertIsNotNone(p.threshold)
        self.assertEqual(p.classify(x[41])['axis']*4+p.classify(x[41])['state'],41)
        self.assertTrue(p.classify(x[41])['admitted'])
        with self.assertRaises(ValueError):p.classify(np.zeros(7))
    def test_interpret_keeps_missing_mass(self):
        class Mock:
            pin='fixture'
            def classify(self,x):return dict(axis=int(x),state=2,admitted=int(x)!=2)
        bb=(Branch('a',.6,(Span('0'),Span('1'))),Branch('b',.4,(Span('2'),Span('3'))))
        i=interpret(bb,Mock(),int)
        self.assertFalse(i.complete);self.assertEqual(tuple(h.mass for h in i.hypotheses),(.6,.4))
        self.assertEqual(len(i.hypotheses[1].missing),1);self.assertFalse(i.authority)
        with self.assertRaises(ValueError):to_hkb_packet(i,b'{}')
    def test_hkb_wire_level_explicit(self):
        name,b,e=next(iter(paired_scenes()));i=reference(b,e)
        raw=b'{"version":"hkb.query.v2","micro":{},"levels":{},"cue64":[]}'
        import json
        q=json.loads(to_hkb_packet(i,raw))
        self.assertEqual(len(q['alternatives']),2)
        self.assertEqual(q['alternatives'][0]['levels'],{'agent':30,'metaphor':12})
        self.assertFalse(any('goal' in a['micro'] for a in q['alternatives']))
        z=replace(i.hypotheses[0],cells=tuple((a,w,None,p,h) for a,w,l,p,h in i.hypotheses[0].cells))
        with self.assertRaises(ValueError):to_hkb_packet(replace(i,hypotheses=(z,i.hypotheses[1])),raw)
    def test_unitary_binding(self):
        b=Basis.create(8311,512);a=INDEX['agent'];m=INDEX['metaphor']
        field={a:(1.,0.,0.),m:(0.,1.,0.)}
        self.assertEqual(b.bind(field,((a,1),(m,-1))).shape,(256,))
        self.assertTrue(np.allclose(b.decode(a,b.code(a,(.2,.3,.5))),(.2,.3,.5),atol=2e-6))
        self.assertIsNone(b.bind(field,((INDEX['goal'],1),)))
        self.assertTrue(np.allclose(bary(phase((.5,.3,.2))),(.5,.3,.2)))
    def test_source_scene_masses(self):
        for _,bb,_ in scenes(8311):
            self.assertAlmostEqual(sum(b.mass for b in bb),1)
            self.assertTrue(all(len(b.spans)==3 for b in bb))
        self.assertEqual(len(list(multi_scenes())),3)

if __name__=='__main__':unittest.main()
