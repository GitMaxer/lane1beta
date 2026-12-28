"""Unit/control tests for detached Mesh temporal audit. No optimizer or skill test."""
import unittest
import torch

from mesh_temporal_probe import coeffs, dist, ideal, matrix_for, payload, retime, h, assert_close_inequality
from ziwago.cortex import moe_cortex as mc

class TemporalContract(unittest.TestCase):
    def test_contraction_norm_bounds_on_shared_input(self):
        gen=torch.Generator().manual_seed(7)
        for _ in range(25):
            M=torch.rand(6,6,generator=gen,dtype=torch.float64)
            M=M/M.sum(1,keepdim=True)
            T=.85*torch.eye(6,dtype=torch.float64)+.15*M
            x=torch.rand(1,6,generator=gen,dtype=torch.float64)*2
            y=torch.rand(1,6,generator=gen,dtype=torch.float64)*2
            z=torch.rand(1,6,generator=gen,dtype=torch.float64)*2
            for r in (.35,.7,.92):
                b=coeffs(T,r); old=dist(x,y); new=dist(ideal(x,T,r,z),ideal(y,T,r,z))
                for k in ("l1","linf"):assert_close_inequality(new[k],b[k]*old[k])
                self.assertAlmostEqual(b["l1"],r)
    def test_outgoing_unit_does_not_imply_linfinity_unit(self):
        M=torch.tensor([[1.,0.],[1.,0.]],dtype=torch.float64)
        T=.85*torch.eye(2,dtype=torch.float64)+.15*M
        c=coeffs(T,.92)
        self.assertAlmostEqual(c["l1"],.92)
        self.assertGreater(c["linf"],1.)
    def test_non_normalized_can_expand(self):
        c=coeffs(torch.tensor([[2.]],dtype=torch.float64),.7)
        self.assertGreater(c["l1"],1.)
    def test_invalid_finite_and_nonnegative_required(self):
        for T,r in ((torch.tensor([[-1.]]),.7),(torch.tensor([[float("nan")]]),.7),(torch.ones(1,1),float("nan")),(torch.ones(1,1),1.01)):
            with self.assertRaises(ValueError):coeffs(T,r)
    def test_zero_field_and_exact_match(self):
        T=torch.eye(3,dtype=torch.float64); x=torch.ones(1,3,dtype=torch.float64)
        z=torch.zeros_like(x)
        self.assertTrue(dist(ideal(x,T,.7,z),ideal(x,T,.7,z))["exact"])
        self.assertTrue(dist(ideal(z,T,.7,z),z)["exact"])
    def test_real_native_map_and_edge_duplication(self):
        mesh=mc.CorticalSynapticMesh(1,8,seed=71,connections_per_source=2)
        mesh.recurrent_targets[:,1]=mesh.recurrent_targets[:,0]
        T,M=matrix_for(mesh)
        self.assertTrue(torch.equal(M.sum(1),torch.ones(8,dtype=torch.float64)))
        self.assertAlmostEqual(coeffs(T,.7)["l1"],.7)
        mesh.recurrent_connection_weights[0,0]=-1
        with self.assertRaises(ValueError):matrix_for(mesh)
    def test_retime_preserves_payload(self):
        chem=mc.MeshChemicalSnapshot(tick_id=7,phase="awake",global_state={"ach":.5},
                                    zone_state=torch.tensor([[1.,0.,0.]]))
        f=mc.ZoneEventFrame(tick_id=7,active_zone_ids=(0,),zone_weights=torch.ones(1),
                                spikes_by_zone=torch.ones((1,1,2)),chemistry=chem)
        g=retime(f,9)
        self.assertEqual(h(payload(f)),h(payload(g)))
        self.assertEqual(g.tick_id,9);self.assertEqual(g.chemistry.tick_id,9)
        self.assertEqual(f.tick_id,7)
    def test_actual_mesh_zero_source_has_no_fresh_final_zone(self):
        # Tiny artificial state, actual native receiver, not observed cortex.
        m=mc.CorticalSynapticMesh(1,8,seed=71,connections_per_source=2)
        m.population_state.fill_(1)
        p=m.integrate(torch.zeros(1,1,8),torch.ones(1),None,0)
        self.assertTrue(bool((p.final_source==-2).all()))
        self.assertTrue(bool((p.activity>0).all()))
        self.assertFalse(bool((p.final_source>=0).any()))
        with self.assertRaises(ValueError):m.integrate(torch.zeros(1,1,8),torch.ones(1),None,0)

if __name__=="__main__":unittest.main()
