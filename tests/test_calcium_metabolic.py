import math
import unittest
import torch
from test_scco_integration import reduced, differences
from ziwago.scco.metabolic import calcium_policy, replay_allowed
from ziwago.core.neuron import USNeuronPool
from ziwago.config import USNeuronCfg

class CalciumTests(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(calcium_policy('phase','nrem'),(1.,0.))
        self.assertEqual(calcium_policy('calcium','nrem'),(8.,.25))
        self.assertEqual(calcium_policy('calcium_costly','rem'),(4.,4.))
        self.assertEqual(calcium_policy('calcium','awake'),(1.,0.))
        self.assertEqual(calcium_policy('calcium','nrem',replay=True),(1.,0.))
        self.assertFalse(replay_allowed('calcium','nrem',.64,.1))
        self.assertTrue(replay_allowed('calcium_costly','nrem',.65,.35))

    def test_mass_balance_and_spike_increment(self):
        c=USNeuronCfg(); n=USNeuronPool(4,c); n.reset_state(1); n.ca.fill_(3.)
        z=torch.zeros(1,4); old=n.ca.clone(); out=n.step(z,z,z,calcium_clearance_scale=8.)
        residual=old*math.exp(-c.dt/c.tau_ca); removed=residual*(-math.expm1(-c.dt*7/c.tau_ca))
        torch.testing.assert_close(n.ca,residual-removed+out.s)
        self.assertAlmostEqual(n.last_scco_ca_removed,float(removed.mean()),places=6)
        n.step(z,z,z);self.assertEqual(n.last_scco_ca_removed,0.)
        n.reset_state(1);self.assertEqual(n.last_scco_ca_removed,0.)

    def test_calcium_decay_stays_nonnegative_when_dt_exceeds_tau(self):
        cfg = USNeuronCfg(dt=25.0, tau_ca=20.0, stochastic=False)
        neuron = USNeuronPool(2, cfg)
        neuron.reset_state(1)
        neuron.ca.fill_(2.0)
        zero = torch.zeros(1, 2)

        neuron.step(zero, zero, zero)

        assert torch.all(neuron.ca >= 0.0)
        torch.testing.assert_close(neuron.ca, torch.full_like(neuron.ca, 2.0 * math.exp(-1.25)))

    def test_invalid_before_change(self):
        n=USNeuronPool(4,USNeuronCfg());n.reset_state(1);z=torch.zeros(1,4);v=n.v_d.clone()
        for scale in (0.,float('nan'),9.):
            with self.assertRaises(ValueError):n.step(z,z,z,calcium_clearance_scale=scale)
            self.assertTrue(torch.equal(n.v_d,v))

    def test_load_charge_and_rollback(self):
        for mode,cost in [('calcium',.25),('calcium_costly',4.)]:
            c=reduced(83);c.learning_enabled=False;c.scco_metabolic_mode=mode;c.chemistry.request_sleep()
            for col in c.moe_cortex.columns:col.pyr.ca.fill_(3.)
            for _ in range(3):
                prev=c.life.previous_load.clone();ca=c.life.previous_ca
                out=c.life.tick(c,torch.zeros(64))
                self.assertTrue(torch.equal(c.chemistry.zone_load,prev.double()))
                self.assertEqual(c.chemistry.last_inputs['ca_mean'],ca)
                for cid in out.active_expert_ids:
                    col=c.moe_cortex.columns[cid];p=col.pyr
                    current=sum(float(getattr(p,k).abs().mean()) for k in ('last_i_ff','last_i_fb','last_i_inh'))+1.5+float(p.noise.abs().mean())
                    self.assertGreater(p.last_scco_ca_removed,0.)
                    expect=c.life.cfg.baseline_load+float(col._last_s.mean())/c.life.cfg.spike_reference_per_ms+current/c.life.cfg.current_reference+cost*p.last_scco_ca_removed
                    self.assertAlmostEqual(float(c.life.previous_load[cid]),expect,places=6)
            snap=c.export_runtime_state();c.life.tick(c,torch.zeros(64));ref=c.export_runtime_state()
            c.load_runtime_state(snap,remove_missing_attributes=True);c.life.tick(c,torch.zeros(64));self.assertEqual(differences(ref,c.export_runtime_state()),[])

    def test_awake_exact(self):
        a=reduced(84);a.learning_enabled=False
        for _ in range(8):a.life.tick(a,torch.ones(64))
        ref=a.export_runtime_state();b=reduced(84);b.learning_enabled=False;b.scco_metabolic_mode='calcium'
        for _ in range(8):b.life.tick(b,torch.ones(64))
        trial=b.export_runtime_state();trial['core'].pop('scco_metabolic_mode')
        def strip(x):
            if isinstance(x,dict):
                for k in ('scco_sleep_gains','scco_basal_gain','scco_apical_gain','scco_rate_scale','scco_ca_scale','scco_ca_cost'):x.pop(k,None)
                for v in x.values():strip(v)
            elif isinstance(x,(list,tuple)):
                for v in x:strip(v)
        strip(trial);self.assertEqual(differences(ref,trial),[])

if __name__=='__main__':unittest.main()
