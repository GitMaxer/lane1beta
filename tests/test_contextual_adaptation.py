import unittest
import numpy as np
from ziwago.scco.contextual_adaptation import ReferenceBank,fit_context

class ContextTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42);self.y=self.rng.normal(0,.3,(20,4));self.bank=ReferenceBank(4,20)
        for k,r in enumerate(self.y):self.bank.remember(k,r)
        self.bank.freeze();self.ids=list(range(20))*2;self.z=np.array([0,0,1,1]);self.c=np.zeros((40,2,2));self.c[:20,:,0]=.2;self.c[20:,:,0]=.8;self.c[:,:,1]=.4
        self.x=np.tile(self.y,(2,1))+3*(self.c[:,self.z,0]-.5)
    def test_context_beats_static(self):
        c=fit_context(self.bank,self.ids,self.x,self.c,self.z,ridge=.01);s=fit_context(self.bank,self.ids,self.x,self.c,self.z,contextual=False,ridge=.01)
        t=self.c[:20].copy();t[:,:,0]=.65;x=self.y+3*(t[:,self.z,0]-.5)
        self.assertLess(np.mean((c.transform(x,t)-self.y)**2),np.mean((s.transform(x,t)-self.y)**2)/20)
        self.assertFalse(c.coefficients.flags.writeable)
    def test_guard_and_locality(self):
        m=fit_context(self.bank,self.ids,self.x,self.c,self.z,margin=0);t=self.c[:1].copy();t[:,0,0]=1.;x=self.x[:1].copy();out,ok=m.transform(x,t,return_support=True)
        np.testing.assert_array_equal(out[:,:2],x[:,:2]);self.assertFalse(ok[:,:2].any());self.assertTrue(ok[:,2:].all())
        x[:,0]+=.1;np.testing.assert_array_equal(m.transform(x,t)[:,1:],out[:,1:])
    def test_reference_budget(self):
        with self.assertRaises(ValueError):self.bank.remember(20,self.y[0])
        with self.assertRaises(ValueError):self.bank.targets([999])
        b=ReferenceBank(4,1);b.remember(0,self.y[0]);
        with self.assertRaises(ValueError):b.remember(1,self.y[1])
    def test_budget_and_validation(self):
        with self.assertRaises(ValueError):fit_context(self.bank,self.ids,self.x,self.c,self.z,max_rows=39)
        with self.assertRaises(ValueError):fit_context(self.bank,self.ids,self.x,self.c,self.z,ridge=0)
        m=fit_context(self.bank,self.ids,self.x,self.c,self.z,max_delta=.1)
        self.assertLessEqual(np.max(np.abs(m.transform(self.x,self.c)-self.x)),.10000001)
        t=self.c.copy();t[0,0,0]=np.nan
        with self.assertRaises(ValueError):m.transform(self.x,t)
