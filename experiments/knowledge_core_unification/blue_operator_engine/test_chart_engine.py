import unittest
import numpy as np
from .engine import *
from .prepared import *
from .work_budget import WorkBudget
from .latent_chart import LatentChart
from .local_unitary import LocalUnitary,givens
class TestChartEngine(unittest.TestCase):
    def test_chart_join_compiled_inverse_and_work(self):
        r=np.random.default_rng(77);n=32
        basis=np.linalg.qr(r.normal(size=(n,n))+1j*r.normal(size=(n,n)))[0]
        groups=tuple((i,i+1)for i in range(0,n,2))
        u=LocalUnitary(groups,tuple(givens(.3,.4)for _ in groups))
        v=LocalUnitary(groups,tuple(givens(.7,-.2)for _ in groups))
        c=LatentChart(basis,('a','b'),(u,v))
        bank=OperatorBank({}, {},charts={'chart':c})
        f=KnowledgeFrame(r.normal(size=64))
        path=('a','b','a','b')
        for mode in ('sequential','fused'):
            p=Program(mode,(Join(f.names,'h'),ChartPath('h','z','chart',path,mode=mode),
                            ChartPath('z','out','chart',path,inverse=True,mode=mode)),'out')
            page=ZonePage(p,np.eye(64));ref=resonate(bank,f,[page],[1]);prep=PreparedResonator(bank,f,[page])
            quote=prep.quote(f,[1])
            z=prep.read(f,[1],budget=WorkBudget({'complex_products':quote.complex_products}))
            np.testing.assert_array_equal(ref.values,z.values)
            np.testing.assert_allclose(z.values[0],f.h,atol=2e-12)
            self.assertFalse(ref.executions[0].lossy)
            self.assertEqual(z.costs.join_terms,64)
            if mode=='fused':
                self.assertLess(z.costs.complex_products,ref.costs.complex_products)
                self.assertEqual(prep.compiled_array_bytes,1024)
            else:self.assertEqual(z.costs.complex_products,ref.costs.complex_products)
if __name__=='__main__':unittest.main()
