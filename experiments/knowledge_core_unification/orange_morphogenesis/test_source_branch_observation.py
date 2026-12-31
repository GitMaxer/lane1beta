import unittest,numpy as np,torch
from types import SimpleNamespace
from .source_branch_observation import source_branch_observation
class SourceBranchObservationTest(unittest.TestCase):
    def fixture(self):
        v=torch.full((1,5,7),-70.);p=torch.zeros_like(v);v[0,0]=torch.arange(7,dtype=torch.float32)*60-70;p[0,0,2]=1
        columns=[SimpleNamespace(dendrite=SimpleNamespace(k=7,branch_v=v,plateau=p)),SimpleNamespace(dendrite=SimpleNamespace(k=7,branch_v=v.clone(),plateau=p.clone()))]
        mass=torch.zeros(2,5);mass[0,0]=2;sp=torch.zeros(2,1,5);sp[0,0,0]=1
        f=SimpleNamespace(tick_id=12,cell_source_mass=mass,spikes_by_zone=sp,mesh_final_source=torch.tensor([[0,-1,-1,-1,-1]]),mesh_activity=torch.tensor([[2.,0,0,0,0]]),active_zone_ids=(0,))
        return f,columns
    def test_only_same_tick_actual_sending_cells(self):
        f,c=self.fixture();z=source_branch_observation(f,c,[12,11],12)
        np.testing.assert_array_equal(z[0,:7],np.arange(7)*2);self.assertEqual(z[0,9],2);np.testing.assert_array_equal(z[1],np.zeros(14))
        c[0].dendrite.branch_v[0,1]=10000;np.testing.assert_array_equal(source_branch_observation(f,c,[12,11],12),z)
        with self.assertRaises(ValueError):source_branch_observation(f,c,[11,11],12)
        with self.assertRaises(ValueError):source_branch_observation(f,c,[12,11],13)
    def test_silent_or_forged_source(self):
        f,c=self.fixture();f.spikes_by_zone.zero_()
        with self.assertRaises(ValueError):source_branch_observation(f,c,[12,11],12)
        f.cell_source_mass.zero_();f.mesh_activity.zero_();f.mesh_final_source.fill_(-1)
        np.testing.assert_array_equal(source_branch_observation(f,c,[12,11],12),np.zeros((2,14)))
