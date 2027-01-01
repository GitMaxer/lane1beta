import unittest
import numpy as np
from .engine import *
from .prepared import *
from .test_engine import fixture
class TestPrepared(unittest.TestCase):
    def test_exact_parity_and_cost_across_masks(self):
        f,b,r=fixture()
        p1=Program('pair',(Phase('object','u','a'),Bind('u','relation','v','or')),'v')
        p2=Program('triple',(Phase('object','different','a'),Bind('different','relation','another','or'),Bind('another','context','result','orc')),'result')
        pages=[ZonePage(p1,r.normal(size=(32,4))),ZonePage(p2,r.normal(size=(64,4))),ZonePage(p2,r.normal(size=(64,4)))]
        prep=PreparedResonator(b,f,pages)
        self.assertEqual(prep.node_count,3)
        for mask in range(1,8):
            g=np.array([(mask>>i)&1 for i in range(3)],dtype=float);g/=g.sum()
            a=resonate(b,f,pages,g);z=prep.read(f,g)
            np.testing.assert_array_equal(a.values,z.values)
            self.assertEqual(a.costs.products,z.costs.products)
            self.assertEqual(a.costs.phase_channels,z.costs.phase_channels)
        f2=KnowledgeFrame(r.normal(size=64))
        np.testing.assert_array_equal(prep.read(f2,[0,1,0]).values,resonate(b,f2,pages,[0,1,0]).values)
        with self.assertRaises(ValueError):prep.read(KnowledgeFrame(f2.h,(16,24,24)),[0,1,0])
    def test_true_multirole_integration(self):
        f,b,r=fixture()
        multi=TensorProductSketch((24,24,16),64,123)
        bank=OperatorBank(dict(b.phases),dict(b.sketches),{'orc3':multi})
        def page(backend):
            p=Program(backend,(MultiBind(('object','relation','context'),'out','orc3',backend),),'out')
            return ZonePage(p,np.eye(64))
        a=resonate(bank,f,[page('event')],[1.])
        z=PreparedResonator(bank,f,[page('event')]).read(f,[1.])
        np.testing.assert_array_equal(a.values,z.values)
        np.testing.assert_allclose(a.values,resonate(bank,f,[page('outer')],[1.]).values,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(a.values,resonate(bank,f,[page('fft')],[1.]).values,atol=1e-12,rtol=1e-12)
        assert a.executions[0].lossy
        assert a.costs.fft_bins==0
        assert a.costs.products>0
    def test_unused_stages_do_not_execute(self):
        f,b,r=fixture()
        p=Program('dead',(Bind('object','relation','unused','or'),),'object')
        page=ZonePage(p,r.normal(size=(24,4)))
        prep=PreparedResonator(b,f,[page]);z=prep.read(f,[1])
        np.testing.assert_array_equal(z.values,resonate(b,f,[page],[1]).values)
        self.assertEqual(z.costs.products,0)
        self.assertEqual(z.evaluated_nodes,())
if __name__=='__main__':unittest.main()
