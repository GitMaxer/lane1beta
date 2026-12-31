"""A comparator declared energy-matched must establish fit displacement parity."""
import unittest
import numpy as np
import torch
from .soma import apply, compile_transfer, MATCH_RTOL, MATCH_ATOL


class FitRMSMatch(unittest.TestCase):
    def test_exact_fit_panel_comparator(self):
        r=np.random.default_rng(42);a=r.uniform(.5,1.5,(6,7));b=np.clip(r.normal(.65,.013,(36,6,7)),0.,2.)
        l=(b*a).sum(-1);stock=8*np.tanh(.18*l+.025*l*l)
        t=compile_transfer(b,stock,a)
        bt,st,at=map(torch.tensor,(b,stock,a));ref=torch.tensor(t.stock_ref)
        x,y=[float((apply(t,bt,st,at,m)-ref).square().mean().sqrt()) for m in ('contrast','postgain')]
        self.assertLessEqual(abs(x-y),MATCH_RTOL*abs(x)+MATCH_ATOL)

    def test_constant_stock_cannot_match_varying_branch_residual(self):
        rng=np.random.default_rng(9);b=rng.uniform(.25,.75,(12,6,7));alpha=np.ones((6,7));stock=np.full((12,6),4.)
        with self.assertRaisesRegex(ValueError,'postgain fit RMS unmatchable'):
            compile_transfer(b,stock,alpha)

    def test_identically_zero_displacement_is_matchable(self):
        b=np.ones((12,6,7))*.5;stock=np.full((12,6),4.);a=np.ones((6,7))
        t=compile_transfer(b,stock,a)
        bt,st,at=map(torch.tensor,(b,stock,a))
        for mode in ('contrast','postgain'):
            self.assertTrue(torch.equal(apply(t,bt,st,at,mode),st))

    def test_varying_stock_cannot_match_zero_branch_residual_with_finite_cap(self):
        b=np.ones((12,6,7))*.5;a=np.ones((6,7));stock=np.tile(np.linspace(3.,5.,12)[:,None],(1,6))
        with self.assertRaisesRegex(ValueError,'postgain fit RMS unmatchable'):
            compile_transfer(b,stock,a)

if __name__=='__main__':unittest.main()
