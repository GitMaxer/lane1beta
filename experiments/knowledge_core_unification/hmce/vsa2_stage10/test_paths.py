import unittest,torch
from .paths import delta_for,learn
class Paths(unittest.TestCase):
    def test_exact_row_budget_and_permuted_dose(self):
        w=torch.full((8,4),.25);t=torch.arange(32).reshape(8,4)%8;q=torch.linspace(-1,1,8)
        a=delta_for(w,t,q,0);b=delta_for(w,t,q,0,sham=True)
        self.assertTrue(a.any());self.assertFalse(torch.equal(a,b))
        torch.testing.assert_close(a.sum(1),torch.zeros(8),rtol=0,atol=1e-6)
        torch.testing.assert_close(a.norm(),b.norm(),rtol=1e-6,atol=1e-8)
        self.assertTrue(((w+a)>0).all())
    def test_no_contact_creation(self):
        w=torch.tensor([[.5,0,.5,0]]*8);t=torch.arange(32).reshape(8,4)%8;q=torch.linspace(-1,1,8)
        for sham in (False,True):
            d=delta_for(w,t,q,1,sham=sham)
            self.assertFalse(d[w==0].any())
            self.assertTrue(torch.equal(w>0,(w+d)>0))
    def test_zero_receipt(self):
        w=torch.full((8,4),.25);t=torch.arange(32).reshape(8,4)%8;q=torch.zeros(8)
        self.assertFalse(delta_for(w,t,q,0).any())
    def test_strict_geometry_rejects_nonfinite_and_index_aliases(self):
        w=torch.full((8,4),.25);t=torch.arange(32).reshape(8,4)%8;q=torch.linspace(-1,1,8)
        for args in ((w,t,q,True),(w,t,q,2),(w,t.float(),q,0),(w,t+9,q,0),(w,t,q*2,0),(w*-1,t,q,0),(w,t,q*float('nan'),0)):
            with self.assertRaises(ValueError):delta_for(*args)
    def test_raw_or_copied_receipts_never_authorize_learning(self):
        row=dict(tick=1,eligible=True,credit=torch.ones(8),eligibility=torch.ones(8,4))
        for rows in ([row],[dict(row)],[]):
            with self.assertRaisesRegex(ValueError,'issued owner-local'):learn(object(),rows)
if __name__=='__main__':unittest.main()
