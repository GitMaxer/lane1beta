"""Wave41 exact native admission and causal zone profiling tests."""
import unittest
from dataclasses import fields, replace
import torch

from dual_time import Epoch
from native_dual_time import HeldInput, replay
from predictive_metabolic import PredictivePolicy
from ziwago.cortex.moe_cortex import CorticalSynapticMesh


def fixture():
    owner=CorticalSynapticMesh(2,8,seed=41,connections_per_source=2)
    owner.population_state.fill_(.7)
    owner.eligibility.fill_(3.)
    owner.recurrent_eligibility.fill_(2.)
    spikes=torch.full((2,1,8), .8)
    weights=torch.tensor([.6,.4])
    chem=torch.tensor([[1.,0.,0.],[.35,.2,0.]])
    schedule=[HeldInput(Epoch(0,16),spikes,weights,chem,.5,1.),
              HeldInput(Epoch(16,32),spikes,weights,chem.flip(0).contiguous(),2.,1.)]
    return owner,schedule


class NativePredictionTests(unittest.TestCase):
    def assert_frame_parity(self,full,fast):
        self.assertEqual(len(full.frames),len(fast.frames))
        for a,b in zip(full.frames,fast.frames):
            for f in fields(a):
                x,y=getattr(a,f.name),getattr(b,f.name)
                if torch.is_tensor(x):
                    self.assertTrue(torch.equal(x.view(torch.int32),y.view(torch.int32))
                                    if x.dtype==torch.float32 else torch.equal(x,y),f.name)
                else:
                    self.assertEqual(x,y,f.name)
        for k in ("population_state","eligibility","recurrent_eligibility"):
            self.assertTrue(torch.equal(getattr(full.owner,k).view(torch.int32),
                                        getattr(fast.owner,k).view(torch.int32)),k)
        self.assertEqual(full.owner.total_steps,fast.owner.total_steps)

    def test_recorded_sleep_runs_every_tick_and_late_probe_exact(self):
        owner,schedule=fixture()
        ticks=frozenset((0,3,15,16,31))
        full=replay(owner,schedule,capture=True,capture_ticks=ticks)
        out=replay(owner,schedule,enabled=True,capture=True,capture_ticks=ticks,
                   recorded_probes=(None,5))
        self.assertEqual(out.epoch_receipts[0]["native_calls"],16)
        self.assertEqual(out.epoch_receipts[0]["witness_checks"],0)
        self.assertEqual(out.epoch_receipts[0]["admitted_at"],None)
        self.assertTrue(all(t>=21 for t in out.epoch_receipts[1]["probe_ticks"]))
        self.assert_frame_parity(full,out)
        self.assertEqual(owner.total_steps,0)

    def test_profiles_preserve_zone_order_and_actual_chemistry(self):
        owner,schedule=fixture()
        out=replay(owner,schedule,enabled=True,predictive=PredictivePolicy())
        a,b=[r["profile"] for r in out.epoch_receipts]
        self.assertNotEqual(a["retention_bin"],b["retention_bin"])
        self.assertNotEqual(a["zones"],b["zones"])
        self.assertEqual(a["zones"][0][1],b["zones"][1][1])
        self.assertEqual(a["zones"][1][1],b["zones"][0][1])
        full=replay(owner,schedule,capture=True)
        self.assertFalse(torch.equal(full.frames[0].local_chemical_gain,full.frames[16].local_chemical_gain))
        recorded=replay(owner,schedule,enabled=True,capture=True,
                        recorded_probes=tuple(r["first_probe"] for r in out.epoch_receipts))
        self.assert_frame_parity(full,recorded)

    def test_invalid_controls_rejected_and_zero_trial_budget_is_unprofiled(self):
        owner,schedule=fixture()
        p=PredictivePolicy(max_trials=0)
        out=replay(owner,schedule,enabled=True,predictive=p)
        self.assertEqual([r["prediction_reason"] for r in out.epoch_receipts],["budget_always"]*2)
        self.assertTrue(all(r["profile"] is None for r in out.epoch_receipts))
        for kw in (dict(predictive=p,capture=True),dict(predictive=p,recorded_probes=(0,0)),
                   dict(recorded_probes=(0,)),dict(recorded_probes=(False,0)),
                   dict(recorded_probes=(15,0)),dict(predictive=replace(p,max_epochs=1))):
            with self.assertRaises(ValueError):
                replay(owner,schedule,enabled=True,**kw)
        self.assertEqual(owner.total_steps,0)


if __name__=="__main__":
    unittest.main()
