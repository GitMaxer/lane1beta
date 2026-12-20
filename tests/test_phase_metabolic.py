import unittest
import torch
from test_scco_integration import reduced, differences
from ziwago.scco.metabolic import phase_rate_scale, replay_allowed, sleep_gains

class PhaseMetabolicTests(unittest.TestCase):
    def test_scales_and_admission(self):
        self.assertEqual([phase_rate_scale('phase',p) for p in ('awake','nrem','rem')],[1.,.1,.25])
        self.assertEqual(phase_rate_scale('phase','nrem',replay=True),1.)
        self.assertEqual(phase_rate_scale('both','nrem'),1.)
        self.assertEqual(sleep_gains('phase','nrem',.7,.3,.8),sleep_gains('both','nrem',.7,.3,.8))
        self.assertTrue(replay_allowed('phase','nrem',.65,.35))
        self.assertFalse(replay_allowed('phase','nrem',.649,.35))
        self.assertFalse(replay_allowed('phase','nrem',.9,.351))
        self.assertFalse(replay_allowed('phase','rem',1.,0.))
        with self.assertRaises(ValueError):replay_allowed('phase','nrem',float('nan'),0.)

    def test_awake_exact(self):
        a=reduced(91);a.learning_enabled=False
        for _ in range(12):a.life.tick(a,torch.ones(64))
        ref=a.export_runtime_state();b=reduced(91);b.learning_enabled=False;b.scco_metabolic_mode='phase'
        for _ in range(12):b.life.tick(b,torch.ones(64))
        trial=b.export_runtime_state();trial['core'].pop('scco_metabolic_mode')
        def strip(x):
            if isinstance(x,dict):
                for k in ('scco_sleep_gains','scco_basal_gain','scco_apical_gain','scco_rate_scale'):x.pop(k,None)
                for v in x.values():strip(v)
            elif isinstance(x,(list,tuple)):
                for v in x:strip(v)
        strip(trial);self.assertEqual(differences(ref,trial),[])

    def test_nrem_rate_does_not_mutate_config(self):
        a=reduced(92);a.learning_enabled=False;a.scco_metabolic_mode='phase';a.chemistry.request_sleep()
        original=[x.pyr.cfg.target_spike_rate for x in a.moe_cortex.columns]
        for _ in range(8):
            prev=a.life.previous_load.clone();ca=a.life.previous_ca
            out=a.life.tick(a,torch.zeros(64))
            self.assertTrue(torch.equal(a.chemistry.zone_load,prev.double()));self.assertEqual(a.chemistry.last_inputs['ca_mean'],ca)
            for i in out.active_expert_ids:self.assertEqual(a.moe_cortex.columns[i]._mod_ctx['scco_rate_scale'],.1)
        self.assertEqual(original,[x.pyr.cfg.target_spike_rate for x in a.moe_cortex.columns])
        snap=a.export_runtime_state();a.life.tick(a,torch.zeros(64));ref=a.export_runtime_state()
        a.load_runtime_state(snap,remove_missing_attributes=True);a.life.tick(a,torch.zeros(64));self.assertEqual(differences(ref,a.export_runtime_state()),[])

    def test_tagged_replay_waits_and_is_admitted(self):
        c=reduced(94);c.life.learning_enabled=True;c.scco_metabolic_mode='phase';cue=torch.ones(64)
        out=c.life.tick(c,cue);c.life.record_credit(c,cue,out,1.);self.assertEqual(len(c.life.replay),1)
        c.chemistry.request_sleep();c.life.last_replay_ms=-1000.
        # Force test conditions, not used in physical experiments.
        c.chemistry.zone_atp.fill_(.55);c.chemistry.zone_ado.fill_(.5)
        c.life.tick(c,torch.zeros(64));self.assertEqual(len(c.life.replay),1);self.assertEqual(c.life.replay_events,0)
        c.chemistry.zone_atp.fill_(1.);c.chemistry.zone_ado.zero_();c.life.previous_load.zero_();c.life.previous_ca=0.
        out=c.life.tick(c,torch.zeros(64));self.assertEqual(len(c.life.replay),0);self.assertEqual(c.life.replay_events,1)
        for i in out.active_expert_ids:
            col=c.moe_cortex.columns[i];self.assertEqual(col._mod_ctx['scco_rate_scale'],1.);self.assertEqual(col._mod_ctx['scco_basal_gain'],1.)

if __name__=='__main__':unittest.main()
