import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .soma import compile_transfer,apply,physical_hook
from .chart_transport import fit as fit_transport,Transport
from .axis_corpus import rows,TEXT,UNKNOWN
from .axis_coverage import calibrate,field
from ziwago.core.dendrite import DendriticTree
class Stage7(unittest.TestCase):
    def make(self):
        r=np.random.default_rng(42);alpha=r.uniform(.5,1.5,(6,7));b=np.clip(r.normal(.65,.013,(36,6,7)),0.,2.)
        l=(b*alpha).sum(-1);stock=8*np.tanh(.18*l+.025*l*l)
        return b,stock,alpha,compile_transfer(b,stock,alpha)
    def test_equal_bounded_fit_and_immutable(self):
        b,s,a,t=self.make();bt=torch.tensor(b,dtype=torch.float64);st=torch.tensor(s,dtype=torch.float64);at=torch.tensor(a,dtype=torch.float64)
        p=apply(t,bt,st,at,'contrast');q=apply(t,bt,st,at,'postgain')
        ref=torch.tensor(t.stock_ref);self.assertTrue(torch.all((p>=0)&(p<=8)))
        dp=float((p-ref).square().mean().sqrt());dq=float((q-ref).square().mean().sqrt())
        self.assertAlmostEqual(dp,dq,places=7)
        with self.assertRaises(ValueError):t.branch_ref[0,0]=0
        with self.assertRaises(ValueError):apply(t,bt,st,at*1.1,'contrast')
    def test_each_branch_ablation_is_local_and_no_constant_answer(self):
        b,s,a,t=self.make();bt=torch.tensor(b,dtype=torch.float64);st=torch.tensor(s,dtype=torch.float64);at=torch.tensor(a,dtype=torch.float64)
        p=apply(t,bt,st,at,'contrast')
        for d in range(7):
            q=apply(t,bt,st,at,'contrast',d);self.assertGreater(float(torch.linalg.norm(q-p)),0)
        ref=torch.tensor(t.branch_ref)[None]
        np.testing.assert_allclose(apply(t,ref,torch.tensor(t.stock_ref)[None],at,'contrast').numpy(),t.stock_ref[None])
    def test_class_hook_is_scoped_and_restores_after_failure(self):
        d=DendriticTree(6,64,seed=90);other=DendriticTree(6,64,seed=93)
        c=SimpleNamespace(learning_enabled=False,life=SimpleNamespace(learning_enabled=False),spiking_language_loop=SimpleNamespace(learning_enabled=False),
            online_learning_enabled=False,dialogue_writes_enabled=False,moe_cortex=SimpleNamespace(columns=[SimpleNamespace(dendrite=d)]))
        original=DendriticTree.step;x=torch.ones(1,64)*.005;y=torch.zeros(1,6)
        with self.assertRaisesRegex(RuntimeError,'deliberate'):
            with physical_hook(c,'centered') as rec:
                d.step(x,y);other.step(x,y);self.assertEqual(len(rec),1)
                raise RuntimeError('deliberate')
        self.assertIs(DendriticTree.step,original);self.assertFalse(hasattr(d,'center_basal_drive'))
        c.learning_enabled=True
        with self.assertRaises(RuntimeError):
            with physical_hook(c,'native'):pass
    def test_invertible_64D_context_transport_no_axis_growth(self):
        rng=np.random.default_rng(5);p=rng.normal(size=(24,64));n=rng.normal(size=(16,64));n[:,0]+=2
        t=fit_transport(p,n)
        for v in p:np.testing.assert_allclose(t.decode(t.encode(v)),v,atol=1e-12,rtol=0)
        with self.assertRaises(ValueError):Transport(t.center,t.direction,17.)
        with self.assertRaises(ValueError):t.center[0]=1.
    def test_all_64_authored_axes_and_missing_separate(self):
        self.assertEqual(len(TEXT),64);self.assertEqual(len(rows()),320)
        self.assertEqual(len({t for i,j,p,t in rows()}|set(UNKNOWN)),336)
        for i in range(64):self.assertEqual(field(i).mask,1<<i)
    def test_calibration_refuses_conflicting_unknown(self):
        y=np.array([0,0]);d=np.array([.01,.01]);m=np.array([.3,.3]);r,g=calibrate(y,d,m,[0,-1])
        self.assertEqual(r,-1.)
if __name__=='__main__':unittest.main()
