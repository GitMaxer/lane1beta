"""Contract checks for fixed dose, projection and refusal, not physical ticks."""
import unittest
import numpy as np
import torch
from experiments.knowledge_core_unification.blue_operator_engine.native_chart_probe import (
    make_actions,projection,rank_audit,weight_tensors,weight_changes,pack_receipt,unpack_receipt,ANGLE,WIDTH,D,ARMS)
from experiments.knowledge_core_unification.blue_operator_engine.phasors import pack_complex,unpack_real


class TestNativeChartProbe(unittest.TestCase):
    def test_exact_equal_single_dose(self):
        actions=make_actions(13217)
        x=np.random.default_rng(42).normal(size=(20,WIDTH))
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        for arm in ("A","B","C"):
            y=pack_complex(unpack_real(x)@actions[arm])
            np.testing.assert_allclose(np.linalg.norm(y,axis=1),1.,atol=2e-15)
            np.testing.assert_allclose(np.sum(x*y,axis=1),np.cos(ANGLE),atol=2e-15)
        np.testing.assert_allclose(actions["AB"],actions["A"]@actions["B"],atol=0)
        np.testing.assert_allclose(actions["BA"],actions["B"]@actions["A"],atol=0)
        self.assertGreater(np.linalg.norm(actions["AB"]-actions["BA"]),.01)
        for arm in ARMS:
            np.testing.assert_allclose(actions[arm].conj().T@actions[arm],np.eye(D),atol=3e-15)

    def test_orthonormal_frozen_projection(self):
        a,b=projection(512),projection(512)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(a.T@a,np.eye(WIDTH),atol=2e-15)
        with self.assertRaises(ValueError):projection(32)

    def test_rank_audit_collision(self):
        z=np.ones((32,32),dtype=complex)
        a=rank_audit(z)
        self.assertEqual(a["rank_rel_1e7"],1)
        self.assertEqual(a["unique_bitwise_rows"],1)

    def test_typed_receipt_lossless_roundtrip(self):
        a={"mesh_trace_full":[1.,2.,3.,4.],"l5_raw":[0.],"l5_pooled64":[1.],
           "l5_native64":[1.],"mesh_projected64":[.123456789012345],"frames":[
              {"mesh":[1.,2.],"mesh_final_source":[0,-2],"router_input":[.5],"zone_atp_ado_load":[[.5,.25,1.]]},
              {"mesh":[3.,4.],"mesh_final_source":[-1,1],"router_input":[-.5],"zone_atp_ado_load":[[.5,.25,1.]]}]}
        d={"records":{"case":{"base":a}}}
        self.assertEqual(unpack_receipt(pack_receipt(d)),d)

    def test_weight_bytes_guard(self):
        snap={"core":{"w_a":torch.ones(2),"u_syn":torch.ones(3),"gain":{"ip_gain":torch.zeros(2)}}}
        ref=weight_tensors(snap)
        self.assertEqual(len(ref),2)
        same={"core":{"w_a":torch.ones(2),"u_syn":torch.zeros(3),"gain":{"ip_gain":torch.zeros(2)}}}
        self.assertEqual(weight_changes(ref,same),[])
        same["core"]["gain"]["ip_gain"][0]=-0.
        self.assertEqual(weight_changes(ref,same),[["core","gain","ip_gain"]])

if __name__=="__main__":unittest.main()
