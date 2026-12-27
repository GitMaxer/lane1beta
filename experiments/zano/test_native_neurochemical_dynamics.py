"""Wave45 independent original native frame/trace/owner qualification."""
import unittest
from unittest.mock import patch
import torch

from dual_time import Epoch
from native_dual_time import HeldInput,replay
from native_neurochemical_dynamics import neurochemical_replay,_DirectEngine,_FieldCache
from native_synaptic_dynamics import ContactMove,WiringEvent,synaptic_replay
from neurochemical_kernel import kernel,KernelUnavailable
from test_native_factorized_dynamics import assert_frames,assert_owner
from test_native_synaptic_dynamics import positive_fixture,wired_native
from test_native_event_dynamics import local_fixture,sparse_fixture
from ziwago.cortex.moe_cortex import CorticalSynapticMesh


def fine_fixture():
    n,z,k=64,3,2
    o=CorticalSynapticMesh(z,n,seed=453,connections_per_source=k)
    dest=torch.arange(n,dtype=torch.long).view(n,1).expand(n,k)
    o.zone_targets=dest.unsqueeze(0).expand(z,n,k).clone()
    o.recurrent_targets=dest.clone()
    o.zone_connection_weights.fill_(.5)
    o.recurrent_connection_weights.fill_(.5)
    o.population_state.fill_(.25)
    sp=torch.full((z,1,n),.6)
    w=torch.ones(z)
    chem=torch.tensor([[1.,0.,0.],[.9,.13,0.],[.8,.01,0.]])
    ach,release=1.,1.
    s=[]
    for i in range(10):
        sp,w,chem=sp.clone(),w.clone(),chem.clone()
        if i==1:sp[1,0,3]=.8
        if i==2:ach=.5
        if i==3:chem[0,2]=.9
        if i==4:chem[2,0]=.2
        if i==5:release=.75
        if i==6:w[1]=.5
        if i==7:sp[0,0,2]=torch.finfo(torch.float32).tiny/4
        if i==8:sp[0,0,2]=0.
        s.append(HeldInput(Epoch(i,i+1),sp,w,chem,ach,release))
    return o,s


class NeurochemicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)
        try:kernel()
        except KernelUnavailable as exc:
            torch.set_num_threads(cls.threads)
            raise unittest.SkipTest(str(exc)) from exc

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_field_and_plasticity_ablations_exact_native(self):
        o,s=positive_fixture()
        untouched,_=positive_fixture()
        full=replay(o,s,capture=True)
        for mode in ("dense","indexed","measured"):
            for tables in (False,True):
                for rec in (False,True):
                    out=neurochemical_replay(o,s,field_mode=mode,tables=tables,recurrent_indexed=rec,
                                             verification_interval=7,capture=True,require_compiled=True)
                    assert_frames(self,full,out)
                    self.assertIsNone(out.fallback_reason)
                    self.assertEqual(out.counters["direct_ticks"],0 if tables else len(full.frames))
                    self.assertEqual(out.counters["native_shadow_ticks"],(len(full.frames)+6)//7)
        assert_owner(self,o,untouched)

    def test_exact_fine_invalidation_ach_load_and_global_release(self):
        o,s=fine_fixture()
        out=neurochemical_replay(o,s,tables=True,verification_interval=128,capture=True,require_compiled=True)
        assert_frames(self,replay(o,s,capture=True),out)
        r=out.epoch_receipts
        self.assertEqual((r[1]["zonal_projected_contacts"],r[1]["qualified_cells"],r[1]["winner_columns"],r[1]["table_contacts"]),(2,1,1,2))
        for i in (2,3,9):
            self.assertEqual((r[i]["zonal_projected_contacts"],r[i]["chemical_rows"],r[i]["qualified_cells"],r[i]["winner_columns"]),(0,0,0,0))
        self.assertEqual((r[4]["zonal_projected_contacts"],r[4]["chemical_rows"],r[4]["qualified_cells"],r[4]["winner_columns"]),(0,1,64,64))
        self.assertEqual((r[5]["zonal_projected_contacts"],r[5]["qualified_cells"],r[5]["winner_columns"]),(0,192,64))
        self.assertEqual((r[6]["zonal_projected_contacts"],r[6]["qualified_cells"]),(0,64))
        for i in (7,8):
            self.assertEqual((r[i]["zonal_partial_rows"],r[i]["qualified_cells"],r[i]["winner_columns"]),(1,1,1))

    def test_tableless_memory_and_traces(self):
        o,s=sparse_fixture()
        a=neurochemical_replay(o,s,tables=True,require_compiled=True,capture=True)
        b=neurochemical_replay(o,s,tables=False,require_compiled=True,capture=True)
        assert_frames(self,a,b)
        assert_frames(self,replay(o,s,capture=True),b)
        self.assertLess(b.cache_peak_bytes,a.cache_peak_bytes)
        self.assertEqual(b.counters["table_contacts"],0)
        self.assertGreater(a.counters["table_contacts"],0)
        self.assertGreater(b.counters["zonal_partial_rows"],0)

    def test_independent_exact_torch_gain_fallback(self):
        o,s=positive_fixture()
        def gain(lib,inputs):
            g=torch.stack([h.zone_state[:,0].clamp(0.,1.)/
                          (1.+(h.zone_state[:,1].clamp_min(0.)/.35).square()) for h in inputs])
            return 2,g
        with patch("native_neurochemical_dynamics._qualify_gain",side_effect=gain):
            out=neurochemical_replay(o,s,require_compiled=True,capture=True)
        self.assertEqual(out.gain_mode,"exact_torch_gain")
        assert_frames(self,replay(o,s,capture=True),out)

    def test_signed_zero_and_cap_fallback(self):
        o,s=local_fixture()
        out=neurochemical_replay(o,s,capture=True)
        self.assertEqual(out.fallback_reason,"negative_sign_bit")
        self.assertEqual(out.counters["fused_ticks"],0)
        assert_frames(self,replay(o,s,capture=True),out)
        with patch("native_neurochemical_dynamics.MAX_FIELD_CACHE_BYTES",0):
            out=neurochemical_replay(o,s,capture=True)
        self.assertEqual(out.fallback_reason,"cache_cap")
        self.assertEqual(out.cache_peak_bytes,0)
        assert_frames(self,replay(o,s,capture=True),out)

    def test_recorded_recurrent_rewiring_with_compiled_field(self):
        o,s=sparse_fixture()
        untouched,_=sparse_fixture()
        ev=(WiringEvent(1,(ContactMove(3,0,9),ContactMove(3,1,9))),
            WiringEvent(3,(ContactMove(3,0,2),ContactMove(9,0,2))),
            WiringEvent(8,(ContactMove(3,0,3),ContactMove(3,1,3))))
        a=neurochemical_replay(o,s,wiring_events=ev,recurrent_indexed=True,
                               require_compiled=True,capture=True)
        assert_frames(self,wired_native(o,s,ev,True),a)
        self.assertEqual(a.counters["index_moves"],6)
        assert_owner(self,o,untouched)

    def test_measured_policy_and_dense_index_switch(self):
        o,s=fine_fixture()
        modes=iter(["dense","indexed"]*5)
        with patch("native_neurochemical_dynamics.FieldCostPolicy.choose",
                   side_effect=lambda *a:(None,next(modes),"test")):
            out=neurochemical_replay(o,s,field_mode="measured",require_compiled=True,capture=True)
        assert_frames(self,replay(o,s,capture=True),out)
        self.assertEqual({r["field_mode"] for r in out.epoch_receipts},{"dense","indexed"})

    def test_selective_capture_and_injected_native_mismatch(self):
        o,s=positive_fixture()
        untouched,_=positive_fixture()
        mask=frozenset((0,3,7,9))
        out=neurochemical_replay(o,s,capture=True,capture_ticks=mask,require_compiled=True)
        assert_frames(self,replay(o,s,capture=True,capture_ticks=mask),out)
        before=out.frames[1].winner_zone.clone()
        out.frames[0].winner_zone.fill_(99)
        self.assertTrue(torch.equal(before,out.frames[1].winner_zone))
        original=_FieldCache.prepare
        def corrupt(cache,*a,**kw):
            field,mode,reason,elapsed=original(cache,*a,**kw)
            field.local_gain[0]=.123456
            return field,mode,reason,elapsed
        with patch("native_neurochemical_dynamics._FieldCache.prepare",corrupt):
            with self.assertRaisesRegex(RuntimeError,"native frame mismatch"):
                neurochemical_replay(o,s,require_compiled=True)
        assert_owner(self,o,untouched)

    def test_source_compiler_flags_capture_contract_and_wave44_regression(self):
        o,s=positive_fixture()
        with patch("neurochemical_kernel.SOURCE_SHA256","invalid"):
            with self.assertRaisesRegex(RuntimeError,"C source not qualified"):
                neurochemical_replay(o,s)
        with patch("native_neurochemical_dynamics.kernel",side_effect=KernelUnavailable("FP guard")):
            a=neurochemical_replay(o,s,capture=True)
        self.assertEqual(a.fallback_reason,"FP guard")
        assert_frames(self,replay(o,s,capture=True),a)
        for opts in (dict(field_mode="other"),dict(tables=1),dict(verification_interval=0),
                     dict(capture_ticks=frozenset({0}))):
            with self.assertRaises(ValueError):neurochemical_replay(o,s,**opts)
        assert_frames(self,replay(o,s,capture=True),synaptic_replay(o,s,require_compiled=True,capture=True))


if __name__=="__main__":unittest.main()
