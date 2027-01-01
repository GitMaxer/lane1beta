import unittest,numpy as np,torch
from .temporal import Witness,fixture,relative,transform
from .composition import corpus,partial,reconcile,field,AXES,equal
from .microzones import graph,distances
from .credit import row_delta
class Stage11(unittest.TestCase):
    def test_invariant_ledger(self):
        for j in range(3):
            r,e,a,t=fixture('fit',j);x=relative(r,e,a,t)
            self.assertEqual(x[1],j)
            self.assertEqual(relative(transform(r,123.,.8),e,a,.8*t)[:2],x[:2])
            self.assertEqual(relative(r,a,e,t)[1],2-j)
    def test_missing_duplicate_conflict(self):
        r,e,a,t=fixture('fit',0);self.assertEqual(relative(r[:-1],e,a,t)[0],'missing')
        self.assertEqual(relative(r+(r[-1],),e,a,t)[0],'conflict')
        self.assertEqual(relative(r[:-1]+(Witness(e,'clock2',100,101),),e,a,t)[0],'conflict')
    def test_uncertain(self):
        r=(Witness('e','a',0,2),Witness('e','b',0,2),Witness('a','a',0,0),Witness('a','b',0,0))
        self.assertEqual(relative(r,'e','a',1)[0],'uncertain')
    def test_partial(self):
        p=partial([field(0,0),None,field(2,1),None]);self.assertEqual(p.mask.bit_count(),2)
        self.assertIsNone(partial([field(1,0),None,None,None]))
        self.assertIsNone(reconcile(field(0,0),field(0,1)));self.assertTrue(equal(reconcile(None,field(0,1)),field(0,1)))
    def test_independent_combinations(self):
        r=corpus();self.assertEqual(len(r),144)
        s={p:{tuple(f.rows for f in fs) for g,q,t,fs in r if q==p} for p in ('fit','cal','held','held_new','held_synonym')}
        self.assertTrue(s['held'].isdisjoint(s['fit']|s['cal']));self.assertEqual(s['held'],s['held_new']);self.assertEqual(s['held'],s['held_synonym'])
    def test_unique_axis_panel(self):
        from .axis_panel import PAIRS
        from ..vsa2_stage7.axis_corpus import rows,UNKNOWN
        from ..vsa2_stage10.axis_fresh import TEXT,FRESH_UNKNOWN
        texts=[t for _,_,_,t in rows()]+[t for a in PAIRS for t in a]+list(TEXT)+list(UNKNOWN)+list(FRESH_UNKNOWN)
        self.assertEqual(len(set(texts)),len(texts))
    def test_factor_score(self):
        from .readout import score
        w=[field(0,0),field(1,1),field(2,0),field(3,2)];a=[w[0],None,field(2,1),None]
        x=score(a,w);self.assertEqual((x['correct'],x['wrong'],x['refused'],x['partial_wrong']),(1,1,2,1))
        self.assertEqual(score([None]*4,[None]*4)['correct'],0)
    def test_graph(self):
        p,e=graph(np.array([[0.,0.],[1.,0.],[0.,1.]]),np.array([[3.,3.]]));self.assertIn((0,1),e);self.assertAlmostEqual(distances([.5,0.],p,e)[0],0.)
        _,e=graph(np.array([[0.,0.],[1.,0.]]),np.array([[.5,0.]]));self.assertEqual(e,())
    def test_margin_credit_requires_issued_receipts(self):
        from .credit import commit_joint,native_learn
        from types import SimpleNamespace
        with self.assertRaisesRegex(ValueError,'exact issued margin'):
            commit_joint(SimpleNamespace(),[],[],())
        with self.assertRaisesRegex(ValueError,'exact issued margin'):
            native_learn(SimpleNamespace(),[])
        for branches in ([True],[7],[0,0]):
            with self.assertRaisesRegex(ValueError,'bounded branch'):
                commit_joint(SimpleNamespace(),[],[],branches)

    def test_row_delta_rejects_malformed(self):
        w=torch.tensor([[.2,.3,.5],[.4,0.,.6]]);t=torch.tensor([[0,1,2],[0,1,2]]);z=torch.tensor([1.,-.7,.2]);pre=torch.tensor([.8,.7])
        for a,b,c,d in ((w,t.float(),z,pre),(w,t-1,z,pre),(w,t,z*torch.nan,pre),(-w,t,z,pre),(w,t,z,pre[:,None])):
            with self.assertRaises(ValueError):row_delta(a,b,c,d)

    def test_row_balance(self):
        w=torch.tensor([[.2,.3,.5],[.4,0.,.6]]);t=torch.tensor([[0,1,2],[0,1,2]]);z=torch.tensor([1.,-.7,.2]);pre=torch.tensor([.8,.7])
        a=row_delta(w,t,z,pre);b=row_delta(w,t,z,pre,True)
        torch.testing.assert_close(a.norm(),b.norm());torch.testing.assert_close(a.sum(1),torch.zeros(2),atol=1e-6,rtol=0);self.assertEqual(float(a[1,1]),0.)
if __name__=='__main__':unittest.main()
