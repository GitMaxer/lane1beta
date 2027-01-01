import unittest
import numpy as np
from .engine import *
from .prepared import *
from .latent_chart import LatentChart
from .local_unitary import LocalUnitary
from .growing_chart import GrowingChart
from .query_session import PreparedModelHandle,PreparedSession
from .work_budget import WorkBudget

class TestVariableChartEngine(unittest.TestCase):
    def fixture(self):
        r=np.random.default_rng(42);n=32
        q=np.linalg.qr(r.normal(size=(n,n))+1j*r.normal(size=(n,n)))[0]
        sizes=(1,3,4,8,2,6,8);groups=[];i=0
        for d in sizes:groups.append(tuple(range(i,i+d)));i+=d
        def unitary(gs):return LocalUnitary(tuple(gs),tuple(np.linalg.qr(r.normal(size=(len(g),len(g)))+1j*r.normal(size=(len(g),len(g))))[0]for g in gs))
        root=LatentChart(q,('a','b'),(unitary(groups),unitary(groups)))
        merged=(groups[0]+groups[1],*groups[2:])
        grown=GrowingChart(root,root.names+('c',),root.local+(unitary(merged),),tuple(merged))
        return root,grown,KnowledgeFrame(r.normal(size=64))
    def reader(self,chart,frame,path,mode):
        bank=OperatorBank({}, {},charts={'chart':chart})
        p=Program(mode,(Join(frame.names,'h'),ChartPath('h','z','chart',path,mode=mode)),'z')
        return bank,ZonePage(p,np.eye(64))
    def test_exact_protected_old_sequential(self):
        a,b,f=self.fixture()
        m,p=self.reader(a,f,('a','b'),'sequential');n,q=self.reader(b,f,('a','b'),'sequential')
        x=resonate(m,f,[p],[1]);z=resonate(n,f,[q],[1])
        np.testing.assert_array_equal(x.values,z.values)
    def test_variable_fused_parity_and_cache(self):
        a,b,f=self.fixture()
        for chart,path in ((a,('a','b')),(b,('a','c','b'))):
            m,p=self.reader(chart,f,path,'variable_fused')
            x=resonate(m,f,[p],[1]);prep=PreparedResonator(m,f,[p])
            z=prep.read(f,[1],budget=WorkBudget({'complex_products':prep.quote(f,[1]).complex_products}))
            np.testing.assert_array_equal(x.values,z.values)
            n,q=self.reader(chart,f,path,'sequential')
            np.testing.assert_allclose(z.values,resonate(n,f,[q],[1]).values,atol=1e-12)
            self.assertLess(z.costs.complex_products,x.costs.complex_products)
            h=PreparedModelHandle(prep);o=object();e=object()
            sess=PreparedSession(h,o,e,b'q',f,1,max_payload_bytes=1024,cache_nodes=False)
            aa=sess.read(o,e,b'q',f,[1],1,h.generation)
            bb=sess.read(o,e,b'q',f,[1],2,h.generation)
            np.testing.assert_array_equal(aa.values,bb.values);np.testing.assert_array_equal(aa.values,z.values)
            self.assertTrue(bb.reused_pages)
if __name__=='__main__':unittest.main()
