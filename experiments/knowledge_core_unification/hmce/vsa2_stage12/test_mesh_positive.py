"""Post-hoc controlled conformance fixture; not a natural Flat cohort.
Uses the actual native MESH integrator and an authored awake chemical frame.
"""
import unittest
from types import SimpleNamespace
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot
from .efficacy import scope,summarize,permitted

class NativeMeshPositive(unittest.TestCase):
    def fixture(self,mode,pre):
        m=CorticalSynapticMesh(1,4,seed=12,connections_per_source=2)
        targets=torch.tensor([[0,1],[0,1],[2,3],[2,3]])
        m.zone_targets.copy_(targets[None]);m.recurrent_targets.copy_(targets)
        m.population_state[0,0]=pre
        c=SimpleNamespace(moe_cortex=SimpleNamespace(synaptic_mesh=m),
            learning_enabled=False,life=SimpleNamespace(learning_enabled=False),
            online_learning_enabled=False,dialogue_writes_enabled=False)
        frame=MeshChemicalSnapshot(1,'awake',{'p_release':1.,'ach':.5,'da_phasic':.2},
            torch.tensor([[1.,0.,0.]]))
        w=m.recurrent_connection_weights.clone()
        with scope(c,mode) as rec:
            res=m.integrate(torch.tensor([[[.9,0.,0.,0.]]]),torch.ones(1),frame,1)
        self.assertEqual(m.total_steps,1)
        self.assertTrue(torch.equal(w,m.recurrent_connection_weights))
        self.assertEqual(len(rec.rows),1)
        with self.assertRaises(ValueError):rec.commit(c)
        return summarize(rec.rows),res.activity.clone()

    def test_positive_effect_and_slot_control(self):
        stock,a=self.fixture('stock',.75)
        actual,b=self.fixture('efficacy',.75)
        sham,c=self.fixture('slot_sham',.75)
        self.assertEqual(actual['recurrent_candidates'],1)
        self.assertEqual(actual['qualified_ticks'],1)
        self.assertEqual(actual['effective_ticks'],1)
        self.assertTrue(permitted(actual['gain'],actual['collateral']))
        self.assertGreater(actual['eligible_contacts'],0)
        self.assertAlmostEqual(actual['dose'],sham['dose'],places=6)
        self.assertAlmostEqual(actual['max_mass_error'],0.,places=6)
        self.assertLess(float(b[0,0]),float(a[0,0]))
        self.assertGreater(float(c[0,0]),float(a[0,0]))
        self.assertLess(sham['gain'],0.)

    def test_zonal_winner_veto(self):
        stock,a=self.fixture('stock',.65)
        actual,b=self.fixture('efficacy',.65)
        self.assertGreaterEqual(actual['near_cells'],1)
        self.assertEqual(actual['recurrent_candidates'],0)
        self.assertEqual(actual['dose'],0.)
        self.assertTrue(torch.equal(a,b))

if __name__=='__main__':unittest.main()
