import numpy as np
import unittest
from .engine import *
from .phasors import PhasePermutation
from .tensor_sketch import TensorSketch

def fixture(seed=123):
    r=np.random.default_rng(seed)
    f=KnowledgeFrame(r.normal(size=64))
    a=PhasePermutation(r.permutation(12),r.uniform(-np.pi,np.pi,12))
    b=PhasePermutation(r.permutation(12),r.uniform(-np.pi,np.pi,12))
    bank=OperatorBank({'a':a,'b':b,'inverse':a.inverse()},{'or':TensorSketch.create(24,24,32,seed),'orc':TensorSketch.create(32,16,64,seed+1)})
    return f,bank,r

class EngineTests(unittest.TestCase):
    def test_local_phase_inverse_noncommute(self):
        f,b,_=fixture();v=f.h.copy()
        p=Program('inverse',(Phase('object','u','a'),Phase('u','v','inverse')),'v')
        result=b.execute(f,p)
        np.testing.assert_allclose(result.output,v[:24],rtol=1e-13,atol=1e-13)
        assert not result.lossy and result.cost.phase_channels==24
        ab=b.execute(f,Program('ab',(Phase('object','u','a'),Phase('u','v','b')),'v'))
        ba=b.execute(f,Program('ba',(Phase('object','u','b'),Phase('u','v','a')),'v'))
        assert np.linalg.norm(ab.output-ba.output)>1 and f.identity==result.frame_identity
        np.testing.assert_array_equal(f.h,v)
        with self.assertRaises(ValueError):f.h.setflags(write=True)

    def test_composition_sketch_parity_and_cost(self):
        f,b,_=fixture()
        def run(backend):return b.execute(f,Program(backend,(Phase('object','u','a'),Bind('u','relation','x','or',backend),Bind('x','context','y','orc',backend)),'y'))
        a=run('event')
        for backend in ('outer','dense','fft','auto'):
            z=run(backend)
            np.testing.assert_allclose(a.output,z.output,rtol=1e-12,atol=1e-12)
            assert z.lossy
        assert a.cost.products>0 and a.cost.phase_channels==12 and a.cost.fft_bins==0
        assert run('fft').cost.fft_bins>0

    def test_zone_gates_full_resonance_immutable(self):
        f,b,r=fixture()
        pages=[ZonePage(Program('raw',(),'object'),r.normal(size=(24,4))),
               ZonePage(Program('p',(Phase('object','u','a'),),'u'),r.normal(size=(24,4))),
               ZonePage(Program('bind',(Bind('object','relation','x','or'),),'x'),r.normal(size=(32,4)))]
        a=resonate(b,f,pages,[.3,0,.7]);z=resonate(b,f,pages,[0,1,0])
        assert a.selected==(0,2) and len(a.executions)==2
        assert a.costs.memory_macs==(24+32)*4 and a.costs.weight_muls==8
        assert z.selected==(1,) and z.costs.products==0
        np.testing.assert_array_equal(a.values[1],0)
        assert a.frame_identity==z.frame_identity==f.identity
        with self.assertRaises(ValueError):a.values.setflags(write=True)
        with self.assertRaises(ValueError):resonate(b,f,pages,[-1,1,1])

    def test_shared_prefix_exact_and_no_cross_frame_cache(self):
        f,b,r=fixture()
        p1=Program('pair',(Phase('object','u','a'),Bind('u','relation','v','or')),'v')
        p2=Program('triple',(Phase('object','different','a'),Bind('different','relation','another','or'),Bind('another','context','result','orc')),'result')
        pages=[ZonePage(p1,r.normal(size=(32,4))),ZonePage(p2,r.normal(size=(64,4)))]
        a=resonate(b,f,pages,[.5,.5],share=True)
        z=resonate(b,f,pages,[.5,.5],share=False)
        np.testing.assert_array_equal(a.values,z.values)
        assert a.costs.cached_steps==2
        assert a.costs.products<z.costs.products and a.costs.phase_channels==12
        f2=KnowledgeFrame(r.normal(size=64))
        assert not np.array_equal(a.values,resonate(b,f2,pages,[.5,.5]).values)
        np.testing.assert_array_equal(resonate(b,f2,pages,[.5,.5]).values,resonate(b,f2,pages,[.5,.5],share=False).values)
    def test_fail_closed_inputs_and_program(self):
        f,b,_=fixture()
        for p in (Program('overwrite',(Phase('object','object','a'),),'object'),Program('bad',(Phase('context','u','a'),),'u'),Program('bad',(Bind('context','relation','u','or'),),'u'),Program('unknown',(),'u')):
            with self.assertRaises(ValueError):b.execute(f,p)
        with self.assertRaises(ValueError):KnowledgeFrame(np.zeros(63))
        with self.assertRaises(ValueError):ZonePage(Program('p',(),'object'),np.array([[np.inf]]))
