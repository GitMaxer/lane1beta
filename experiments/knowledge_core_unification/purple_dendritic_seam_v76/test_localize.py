import unittest,types,torch
from ziwago.core.dendrite import DendriticTree
from localize import clone
from summarize import permit
class Test(unittest.TestCase):
    def forward(self,mode):
        d=DendriticTree(4,64,7,seed=19);d.strict_event_integrity=True
        x=torch.randn(1,64,generator=torch.Generator().manual_seed(7))*.08
        f=d.step if mode=='native' else types.MethodType(clone(mode)[0],d)
        for _ in range(4):g=f(x,torch.zeros(1,4),apical_potential=torch.full((1,4),-70.),dt=1.)
        return d,g
    def test_exact_vanilla(self):
        a,b=self.forward('native');x,y=self.forward('vanilla_clone')
        for k in ('branch_v','plateau','_last_branch_act','_last_on'):self.assertTrue(torch.equal(getattr(a,k),getattr(x,k)))
        self.assertTrue(torch.equal(b,y))
    def test_soma_only_no_upstream_change(self):
        a,b=self.forward('native');x,y=self.forward('soma_linear_clamp')
        for k in ('branch_v','plateau','_last_branch_act','_last_on'):self.assertTrue(torch.equal(getattr(a,k),getattr(x,k)))
        self.assertFalse(torch.equal(b,y))
    def test_no_plateau_no_change_when_zero(self):
        a,b=self.forward('native');self.assertFalse(bool(a._last_on.any()))
        x,y=self.forward('no_plateau_drive');self.assertTrue(torch.equal(a._last_branch_act,x._last_branch_act));self.assertTrue(torch.equal(b,y))
    def test_criterion_rejects_nuisance_gain(self):
        def row(role,rev,context):
            q={f:{'relative_mean':v}for f,v in zip(('role','reverse','context','attribute'),(role,rev,context,1.))}
            return dict(stages={'soma':{'development':q,'held':q}},soma_saturated=0.)
        x=row(3,3,2);b=row(2,2,1);r=row(1,1,1)
        self.assertFalse(any(permit(x,b,r).values()))
        self.assertTrue(all(permit(row(3,3,1),b,r).values()))
if __name__=='__main__':unittest.main()
