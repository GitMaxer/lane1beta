import unittest
import numpy as np
from .engine import *
from .prepared import *
from .work_budget import WorkBudget,BudgetExceeded
from .local_unitary import LocalUnitary,givens
from .test_engine import fixture
class TestWorkBudget(unittest.TestCase):
    def test_bounds_all_backends_and_sparse_phase(self):
        for seed in range(8):
            f,b,r=fixture(seed)
            m=TensorProductSketch((24,24,16),64,seed)
            u=LocalUnitary(tuple((i,i+1)for i in range(0,12,2)),tuple(givens(.3,.4)for _ in range(6)))
            bank=OperatorBank(dict(b.phases),dict(b.sketches),{'m':m},{'u':u})
            for backend in ('event','fft','dense','auto','outer','direct'):
                p=Program(backend,(Unitary('object','u','u'),Phase('u','v','a'),Bind('v','relation','z','or',backend)),'z')
                mb=backend if backend!='direct' else 'event'
                p2=Program(mb,(MultiBind(('object','relation','context'),'z','m',mb),),'z')
                pages=[ZonePage(p,r.normal(size=(32,4)),True),ZonePage(p2,r.normal(size=(64,4)))]
                prep=PreparedResonator(bank,f,pages)
                for sparsity in (0.,.5,.9,1.):
                    h=f.h.copy();h[r.random(64)<sparsity]=0;frame=KnowledgeFrame(h)
                    for trace in (False,True):
                        q=prep.quote(frame,[.5,.5],trace=trace)
                        z=prep.read(frame,[.5,.5],trace=trace,budget=WorkBudget({k:getattr(q,k)for k in q.__dataclass_fields__}))
                        self.assertTrue(all(getattr(z.costs,k)<=getattr(q,k)for k in q.__dataclass_fields__))
    def test_budget_refusal_before_read_and_fallback(self):
        f,b,r=fixture()
        p=Program('p',(Bind('object','relation','v','or','dense'),),'v')
        p2=Program('local',(),'object')
        pages=[ZonePage(p,r.normal(size=(32,4))),ZonePage(p2,r.normal(size=(24,4)))]
        prep=PreparedResonator(b,f,pages)
        with self.assertRaises(BudgetExceeded):prep.read(f,[1,0],budget=WorkBudget({'products':100}))
        a=prep.read(f,[0,1],budget=WorkBudget({'products':0}))
        self.assertEqual(a.costs.products,0)
        np.testing.assert_array_equal(a.values,prep.read(f,[0,1]).values)
if __name__=='__main__':unittest.main()
