import unittest
from types import SimpleNamespace
import numpy as np
import torch
import rival_guard as rg

class RivalTests(unittest.TestCase):
    def test_exact_dominance_bounds(self):
        rng=np.random.default_rng(42)
        for _ in range(25):
            p=rng.normal(size=(20,16));c=rng.normal(size=(20,4));b=-rng.random((20,4));eligible=rng.random((20,4))>.25
            C,d,ids=rg.compress(p,c,b,eligible);self.assertLessEqual(len(C),40)
            for _ in range(25):
                z=rng.normal(size=16)*rng.random()
                self.assertEqual(bool(np.all((c*(p@z)[:,None])[eligible]>=b[eligible])),bool(np.all(C@z>=d)))
            for (i,j),r,h in zip(ids,C,d):
                self.assertTrue(np.array_equal(r,np.sign(c[i,j])*p[i]));self.assertEqual(h,b[i,j]/abs(c[i,j]))
    def test_opposed_bounds_and_projection(self):
        p=np.array([[1.,0.],[0.,1.]])
        c=np.array([[1.,2.,-3.,0.],[1.,-2.,1.,-1.]])
        b=np.array([[-.2,-.1,-.3,0.],[-.2,-.1,-.01,-.4]])
        C,d,ij=rg.compress(p,c,b,np.ones_like(c,dtype=bool))
        x=torch.tensor([1.,-1.]);z,s=rg.bounded_project(x,C,d)
        self.assertAlmostEqual(float(z[0]),.1,places=6);self.assertAlmostEqual(float(z[1]),-.01,places=6)
        self.assertLessEqual(float(z.norm()),float(x.norm()))
        self.assertTrue(np.all(C@z.numpy()>=d-1e-6));self.assertFalse(s["fallback"])
    def test_nonbinding_and_zero_coeff(self):
        p=np.ones((1,2));c=np.zeros((1,4));b=-np.ones((1,4));C,d,k=rg.compress(p,c,b,np.ones_like(c,bool))
        x=torch.tensor([1.,2.]);z,s=rg.bounded_project(x,C,d)
        self.assertIs(z,x);self.assertEqual(s["ratio"],1.)
    def test_joint_actual_direction_and_dose(self):
        # Small real rank-one matrix adapter, no model or external fit.
        for arm in rg.ARMS:
            torch.manual_seed(9);W=torch.rand(516,6)*.02
            old={f"train-0-{i%5}-giver-{i//5}":(torch.randn(516)*.04,i%5+1)for i in range(10)}
            B=SimpleNamespace(entries=old,targets=list(range(1,6)),epochs=(1,1,1,1),check=lambda full=False:None,declaration=lambda:[])
            events=[];g=rg.RivalGuard(arm,events.append,B)
            x=torch.randn(516)*.05; loop=SimpleNamespace(w_projector=W,token_to_col={**{i:i-1 for i in range(1,6)},50256:5})
            def update(w,v,e,gain,**kw):
                b=w.clone();w.add_(torch.outer(v,e),alpha=gain);return (gain*float(torch.outer(v,e).norm()),float((w-b).norm()))
            scope=SimpleNamespace(current=dict(role="ONSET",target=1,lesson_id="wave4-0-train-2-0-giver-0",ticks=[601],w_before="x"),active=True)
            g.attach(scope,loop,update);e=torch.tensor([.9,-.2,-.2,-.2,-.2,-.1])
            g(W,x,e,.1,optimizer="sgd",weight_decay=0.)
            scope.current=dict(role="STOP",target=50256,lesson_id="wave4-0-train-2-0-giver-0",ticks=[605],w_before="x")
            e=torch.tensor([-.2,-.2,-.2,-.2,-.1,.9])
            g(W,x,e,.1,optimizer="sgd",weight_decay=0.);g.detach()
            self.assertEqual([r["stage"]for r in events],["frozen_A","rival_guard","margin_guard","rival_guard","margin_guard"])
            self.assertTrue(all(r["compression_count"]<=20 for r in events if r["stage"]=="rival_guard"))
    def test_stale_bank_epoch_fails_closed(self):
        bank=rg.FrozenBank.__new__(rg.FrozenBank)
        bank.epochs=(3,4,5,6)
        bank.writer=SimpleNamespace(registry=SimpleNamespace(epoch=3),leaf_registry=SimpleNamespace(epoch=4),fact_registry=SimpleNamespace(epoch=5,sources=SimpleNamespace(epoch=7)))
        bank.seals={}
        with self.assertRaisesRegex(RuntimeError,"unchanged current A source epochs"):bank.check()
    def test_archive_parts_exact(self):
        import archive_parts as ap
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);original=root/"x.zip";original.write_bytes(bytes(range(251))*10);manifest=root/"x.parts.json";old=ap.LIMIT;ap.LIMIT=500
            try:
                ap.split(original,manifest);ap.join(manifest,root/"restored.zip");self.assertEqual(original.read_bytes(),(root/"restored.zip").read_bytes())
            finally:ap.LIMIT=old
if __name__=="__main__":unittest.main()
