"""Standalone CPU qualification tests; run in isolated pinned checkout."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ziwago.cortex import moe_cortex as mc
import ordered_mesh_probe as om


class OrderedMeshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def verify(self,mesh,x):
        p=om.prepare(mesh.zone_targets)
        t,w,k=mesh.zone_targets,mesh.zone_connection_weights,mesh.connections_per_source
        record=om.comparison(p,x,t,w,k)
        self.assertTrue(record["ordered_stock_exact"])
        self.assertTrue(record["ordered_oracle_exact"])
        self.assertTrue(record["stock_oracle_exact"])
        return record,p

    def test_native_topology_degree_and_each_slot_preserved(self):
        for z,p in [(4,256),(16,1024)]:
            m,x=om.fixture(z,p,.01,71)
            r,plan=self.verify(m,x)
            # All original ordinal slots appear once and are strictly
            # increasing inside each destination segment.
            self.assertTrue(np.array_equal(np.sort(plan.ordinals),np.arange(z*p*4)))
            for d in range(z*p):
                ids=plan.ordinals[plan.offsets[d]:plan.offsets[d+1]]
                self.assertTrue(np.all(np.diff(ids)>0))
                self.assertTrue(np.all(m.zone_targets.numpy().reshape(-1)[ids]+(ids//(p*4))*p==d))
            self.assertEqual(len(plan.offsets_bytes)+len(plan.ordinals_bytes),4*(z*p+1+z*p*4))
            self.assertFalse(plan.ordinals.flags.writeable)

    def test_density_panel_and_negative_inputs(self):
        for rate in [0.,.001,.01,.02,.1,1.]:
            for seed in [71,97]:
                with self.subTest(rate=rate,seed=seed):
                    m,x=om.fixture(4,256,rate,seed)
                    x.view(-1)[::7].mul_(-1.)
                    self.verify(m,x)

    def test_duplicate_destinations_signed_zero_and_subnormal(self):
        m,x=om.fixture(4,256,.25,71,pattern="duplicate")
        x.view(-1)[::5]=-0.
        m.zone_connection_weights.view(-1)[::11]=-0.
        # Smallest subnormal positive plus tiny values, no zero-skipping.
        smallest=torch.nextafter(torch.tensor(0.,dtype=torch.float32),torch.tensor(1.,dtype=torch.float32))
        x.view(-1)[1]=smallest
        m.zone_connection_weights.view(-1)[4:8]=1.
        rec,_=self.verify(m,x)
        self.assertTrue(rec["output_finite"])

    def test_collision_original_order_negative_control(self):
        # The same positive multiset 2**24,1,1 is order-sensitive in FP32.
        # All edges target 0, including four duplicate slots.
        m,_=om.fixture(1,4,0.,71,pattern="all_hot")
        x=torch.tensor([[[1.,0.,0.,0.]]],dtype=torch.float32)
        m.zone_connection_weights.zero_()
        m.zone_connection_weights[0,0]=torch.tensor([2**24,1.,1.,0.])
        rec,plan=self.verify(m,x)
        reverse=om.sequential_oracle(x,m.zone_targets,m.zone_connection_weights,4,reverse=True)
        ordered=om.project_ordered(plan,x,m.zone_targets,m.zone_connection_weights,4)
        self.assertNotEqual(float(ordered[0,0,0]),float(reverse[0,0,0]))
        self.assertEqual(float(ordered[0,0,0]),float(2**24))
        self.assertEqual(float(reverse[0,0,0]),float(2**24+2))

    def test_finite_overflow_distinct_from_nonfinite_inputs(self):
        m,x=om.fixture(1,4,.5,71,pattern="all_hot")
        x[0,0,0]=torch.finfo(torch.float32).max
        m.zone_connection_weights[0,0,0]=torch.finfo(torch.float32).max
        rec,_=self.verify(m,x)
        self.assertFalse(rec["output_finite"])

    def test_refusals_nonfinite_invalid_and_wrong_scope(self):
        m,x=om.fixture(2,32,.1,71)
        t,w,k=m.zone_targets,m.zone_connection_weights,4
        plan=om.prepare(t)
        for value in (float("nan"),float("inf"),-float("inf")):
            bad=x.clone();bad[0,0,0]=value
            with self.assertRaisesRegex(ValueError,"nonfinite spikes"):
                om.project_ordered(plan,bad,t,w,k)
            bad=w.clone();bad[0,0,0]=value
            with self.assertRaisesRegex(ValueError,"nonfinite or negative weights"):
                om.project_ordered(plan,x,t,bad,k)
        bad=w.clone();bad[0,0,0]=-1.
        with self.assertRaisesRegex(ValueError,"negative weights"):
            om.project_ordered(plan,x,t,bad,k)
        bad=t.clone();bad[0,0,0]=32
        with self.assertRaisesRegex(ValueError,"out of range"):
            om.prepare(bad)
        bad=t.clone();bad[0,0,0]=-1
        with self.assertRaisesRegex(ValueError,"out of range"):
            om.prepare(bad)
        for args in [(x.double(),t,w,k),(x.repeat(1,2,1),t,w,k),(x,t,w,3),
                     (torch.zeros(2,1,64)[:,:,::2],t,w,k),
                     (x,t,w.double(),k),(x,t.float(),w,k)]:
            with self.assertRaises(ValueError):om.project_ordered(plan,*args)
        before=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            with self.assertRaisesRegex(ValueError,"default dtype"):
                om.project_ordered(plan,x,t,w,k)
        finally:torch.set_default_dtype(before)

    def test_stale_topology_replacement_mutation_and_storage_bypass(self):
        m,x=om.fixture(2,32,.1,71)
        t,w,k=m.zone_targets,m.zone_connection_weights,4
        p=om.prepare(t)
        with self.assertRaisesRegex(ValueError,"owner/replacement"):
            p.verify(t.clone())
        t[0,0,0]=(int(t[0,0,0])+1)%32
        with self.assertRaisesRegex(ValueError,"version changed"):
            p.verify(t)
        p=om.prepare(t)
        v=t._version
        t.data[0,0,0]=(int(t[0,0,0])+1)%32
        self.assertEqual(t._version,v)
        with self.assertRaisesRegex(ValueError,"bytes changed"):
            p.verify(t)
        p=om.prepare(t)
        self.assertTrue(om.comparison(p,x,t,w,k)["ordered_stock_exact"])

    def test_stock_nan_and_cpu_thread_controls(self):
        record=om.adversarial_receipts(71)
        self.assertEqual(record["stock_nan_output_count"],1)
        self.assertTrue(record["candidate_nan_rejected"])
        self.assertNotEqual(record["collision"]["ordered_value"],record["collision"]["reverse_value"])
        threads=torch.get_num_threads()
        try:
            for n in (1,2):
                torch.set_num_threads(n)
                m,x=om.fixture(4,256,.02,71,pattern="duplicate")
                self.verify(m,x)
        finally:
            torch.set_num_threads(threads)

    def test_dynamic_weights_never_cached(self):
        m,x=om.fixture(2,32,1.,71)
        t,w,k=m.zone_targets,m.zone_connection_weights,4
        p=om.prepare(t)
        previous=om.project_ordered(p,x,t,w,k)
        w[0].mul_(.5)
        new=om.project_ordered(p,x,t,w,k)
        self.assertFalse(om.bits_equal(previous,new))
        self.assertTrue(om.bits_equal(new,om.STOCK(x,t,w,k)))
        replacement=w.clone().mul_(.5)
        current=om.project_ordered(p,x,t,replacement,k)
        self.assertTrue(om.bits_equal(current,om.STOCK(x,t,replacement,k)))
        self.assertFalse(om.bits_equal(new,current))

    def test_equal_winner_tie_and_whole_mesh_parity(self):
        # Identical zone proposals, equal gate; stock max selects first zone.
        a=mc.CorticalSynapticMesh(2,4,seed=71,connections_per_source=4,collect_telemetry=True)
        a.zone_targets[1].copy_(a.zone_targets[0])
        b=copy.deepcopy(a)
        p=om.prepare(b.zone_targets)
        x=torch.ones(2,1,4)
        g=torch.ones(2)
        for tick in range(1,4):
            cap=(tick%2==1)
            r=a.integrate(x,g,None,tick,capture_eligibility=cap)
            with patch.object(mc,"_project_zonal_events",lambda s,t,w,k,**kw:om.project_ordered(p,s,t,w,k,**kw)):
                q=b.integrate(x,g,None,tick,capture_eligibility=cap)
            om._pattern_equal(r,q)
            self.assertTrue(torch.all(r.winner_zone[r.winner_zone>=0]==0))
            self.assertEqual(om._mesh_digest(a),om._mesh_digest(b))
        self.assertIs(mc._project_zonal_events,om.STOCK)

    def test_actual_cortex_observation_and_restore(self):
        for telemetry in [False,True]:
            with self.subTest(telemetry=telemetry):
                record=om.native_cortical_frames(71,8,telemetry=telemetry)
                self.assertTrue(record["restore_exact"])
                self.assertEqual(len(record["frames"]),8)
                self.assertGreater(sum(f["actual_source_nonzero"] for f in record["frames"]),0)
                self.assertEqual(record["restored_mesh_sha256"],record["initial_mesh_sha256"])
                self.assertIs(mc._project_zonal_events,om.STOCK)


if __name__ == "__main__":
    unittest.main(verbosity=2)
