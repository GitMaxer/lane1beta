import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .native_burst_causal import parameters,scoped_causal_pyr,lock_selection,CONDITIONS
from .native_phasor_availability import ARMS
from .native_phasor_transport import pack,unpack

class DummyPool:
    def __init__(self):
        self.refr=torch.zeros(1,4);self.energy=torch.ones(1,4);self.ado_i=torch.zeros(1,4)
        self.theta=torch.full((1,4),-52.);self.last=None
    def step(self,a,n,g,i,**kw):
        self.last=(i.clone(),kw.copy())
        return SimpleNamespace(v_s_pre_reset=torch.full((1,4),-51.),theta_eff=torch.full((1,4),-52.-kw.get('vth_shift',0.)),s=torch.ones(1,4),refractory_dwell_summary={'valid':True})
class TestCausalPilot(unittest.TestCase):
    def test_independent_condition_axes(self):
        for c in CONDITIONS:
            shift,f=parameters(c);self.assertTrue(shift==0 or f==1)
        self.assertEqual(parameters('stock'),(0.,1.))
        self.assertEqual(parameters('threshold_1.5'),(1.5,1.))
        self.assertEqual(parameters('tonic_0.5'),(0.,.5))
        with self.assertRaises(ValueError):parameters('combo')
    def test_scoped_existing_call_arguments_only(self):
        a,b=DummyPool(),DummyPool();core=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[SimpleNamespace(pyr=a)]),chemistry=SimpleNamespace(tick=1))
        x=torch.ones(1,4);i=torch.full((1,4),1.5);orig=DummyPool.step
        with scoped_causal_pyr(core) as s:
            s.update(armed=True,condition='threshold_1.0',rows=[])
            b.step(x,x,x,i,vth_shift=.2);self.assertEqual(b.last[1]['vth_shift'],.2)
            a.step(x,x,x,i,vth_shift=.2)
            self.assertAlmostEqual(a.last[1]['vth_shift'],-.8);self.assertTrue(torch.equal(a.last[0],i))
            self.assertTrue(torch.equal(a.theta,torch.full((1,4),-52.)));self.assertTrue(torch.equal(a.refr,torch.zeros(1,4)))
            s.update(condition='tonic_0.5',rows=[])
            a.step(x,x,x,i,vth_shift=.2)
            self.assertAlmostEqual(a.last[1]['vth_shift'],.2);self.assertTrue(torch.equal(a.last[0],i*.5))
            np.testing.assert_array_equal(unpack(s['rows'][0]['i_ext_original']),i.numpy())
            self.assertTrue(torch.equal(i,torch.full((1,4),1.5)))
        self.assertIs(DummyPool.step,orig)
    def test_lock_selection_before_held(self):
        rng=np.random.default_rng(42);rows=[]
        for split in ('fit','cal','held'):
            r={'split':split}
            if split!='held':
                r['causal']={}
                for c in CONDITIONS:
                    r['causal'][c]={}
                    for a in ARMS:
                        ratios=[.3,.4,0.,0.] if c=='threshold_1.0' else [0.,.95,0.,0.]
                        r['causal'][c][a]={'records':[dict(spike_count=q*100,neuron_count=100,router=pack(rng.normal(size=64))) for q in ratios]}
            rows.append(r)
        z=lock_selection(rows);self.assertEqual(z['chosen'],'threshold_1.0');self.assertTrue(z['qualified'])
        rows[-1]['causal']={'leak':1}
        with self.assertRaises(RuntimeError):lock_selection(rows)
if __name__=="__main__":unittest.main()
