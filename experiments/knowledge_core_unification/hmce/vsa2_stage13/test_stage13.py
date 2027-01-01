import unittest
from types import SimpleNamespace
import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot
from .alignment import direction,install_direction,mean_proposal,select,qualify_changes,FactorCharts
from .mesh import TickModel,qualified,scope,aggregate
from ..vsa2_stage12.geometry import TypedCharts
from ..vsa2_stage11.composition import field,AXES
from ...global_merge.native_memory_response import code

class Alignment(unittest.TestCase):
    def test_select_requires_safety(self):
        base=dict(correct=2,wrong=0,unknown_admit=0,margin_delta=0.,effect=0.,positive_groups=0)
        good=dict(correct=3,wrong=0,unknown_admit=0,margin_delta=.2,effect=.3,positive_groups=2)
        self.assertEqual(select({'stock':base,'good':good,'wrong':{**good,'correct':4,'wrong':1}}),'good')
        self.assertEqual(select({'stock':base,'unknown':{**good,'unknown_admit':1}}),'stock')
        self.assertEqual(select({'stock':base,'noeffect':{**good,'effect':0}}),'stock')
    def test_interference_gate(self):
        x=np.array([[.2,0,0,0],[.1,0,0,0]])
        self.assertGreater(qualify_changes(x,0)[0],0.)
        x[:,1]=-3
        self.assertEqual(qualify_changes(x,0)[0],0.)
    def test_differential_contrast(self):
        a=torch.ones(3,7);w=torch.ones(7,3,4);b=a.clone();b[:,2]+=.01
        p=((a,w),);proposal=mean_proposal(p,[((b,w),)])
        d=direction(p,proposal,2);x=install_direction(p,[d]);y=install_direction(p,[d],shift=1)
        self.assertTrue(torch.allclose(x[0][0].sum(-1),a.sum(-1)))
        self.assertTrue(torch.equal(x[0][1],w))
        self.assertAlmostEqual(float((x[0][0]-a).norm()),float((y[0][0]-a).norm()),places=6)
        self.assertFalse(torch.equal(x[0][0],y[0][0]))
        self.assertTrue(torch.equal(install_direction(p,[direction(p,proposal,0)])[0][0],a))
    def test_row_mass_reduction_precision(self):
        g=torch.Generator().manual_seed(2);a=.5+torch.rand(128,7,generator=g);w=torch.ones(7,128,64);d=torch.rand(128,7,generator=g)*.2
        b,_=install_direction(((a,w),),[(d,)])[0]
        # Installed values remain at native precision. The audit must not
        # reject a summation artifact bigger than the actual conserved mass.
        self.assertLess(float((b.double().sum(-1)-a.double().sum(-1)).abs().max()),1.e-6)
        self.assertTrue(torch.equal(w,install_direction(((a,w),),[(d,)])[0][1]))
    def test_joint_geometry(self):
        f=field(0,0);base=TypedCharts([((f,None,None,None),{'head':(np.arange(64),None)})]*2)
        chart=FactorCharts(base,AXES);a=chart.transport(f,(.18,0,0,0))
        np.testing.assert_array_equal(chart.transport(f,(0,0,0,0)),code(f))
        self.assertAlmostEqual(float(a@a),1.)
        self.assertGreater(float(np.linalg.norm(a-code(f))),0.)
        with self.assertRaises(ValueError):chart.transport(f,(1.,0,0,0))
    def test_tick_model(self):
        x=np.array([[np.eye(3)[i]]*2 for i in range(3)])
        m=TickModel(x,[0,1,2])
        self.assertGreater(m.margin(x[0,0],0,0),m.margin(x[1,0],0,0))
        self.assertTrue(qualified(.1,.1,.1,.1));self.assertFalse(qualified(0,.1,.1,0))

class NativePositive(unittest.TestCase):
    def run_fixture(self,mode):
        m=CorticalSynapticMesh(1,4,seed=13,connections_per_source=2)
        targets=torch.tensor([[0,1],[0,1],[2,3],[2,3]])
        m.zone_targets.copy_(targets[None]);m.recurrent_targets.copy_(targets)
        m.population_state[0,0]=.75
        c=SimpleNamespace(moe_cortex=SimpleNamespace(synaptic_mesh=m),learning_enabled=False,
            life=SimpleNamespace(learning_enabled=False),online_learning_enabled=False,dialogue_writes_enabled=False)
        frame=MeshChemicalSnapshot(1,'awake',{'p_release':1.,'ach':.5,'da_phasic':.2},torch.tensor([[1.,0.,0.]]))
        class FixtureObjective:
            def margin(self,a,index,witness):return float(a[0])
        w=m.recurrent_connection_weights.clone()
        with scope(c,mode,FixtureObjective(),0,switch_tick=0) as rows:
            out=m.integrate(torch.tensor([[[.9,0.,0.,0.]]]),torch.ones(1),frame,1)
        self.assertTrue(torch.equal(w,m.recurrent_connection_weights));self.assertEqual(m.total_steps,1)
        return aggregate(rows),float(out.activity[0,0])
    def test_opposed_physics_and_semantics(self):
        stock,a=self.run_fixture('stock')
        phys,b=self.run_fixture('physical')
        sem,c=self.run_fixture('aligned')
        sham,d=self.run_fixture('slot_sham')
        self.assertLess(b,a);self.assertGreater(c,a);self.assertLess(d,a)
        self.assertGreater(sem['semantic_gain'],0);self.assertLess(sem['physical_gain'],0)
        self.assertGreater(phys['physical_gain'],0);self.assertLess(phys['semantic_gain'],0)
        self.assertAlmostEqual(sem['dose'],sham['dose'],places=6)
        self.assertEqual(sem['effective_ticks'],1)
if __name__=='__main__':unittest.main()
