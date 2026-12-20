import unittest
import torch
from test_scco_integration import reduced, differences
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.scco.tagged_audit import audited_capture

class TaggedAuditTests(unittest.TestCase):
    def make(self,sign='exc'):
        s=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
        s.w_slow.fill_(.3 if sign=='exc' else -.3);s.w_fast.fill_(.2 if sign=='exc' else -.2);s.tag.fill_(1.)
        return s
    def test_selective_capture_and_mass_balance(self):
        for sign in ('exc','inh'):
            s=self.make(sign);s.mask[1,0]=False;before=s.w_slow+s.w_fast
            stats,a=audited_capture(s,torch.tensor([1.,0.,0.]),.1)
            self.assertEqual(stats['matching_synapses'],1);self.assertEqual(a['transferred_synapses'],1);self.assertEqual(a['consumed_without_transfer'],0);self.assertEqual(a['changes_outside_cue'],0)
            torch.testing.assert_close(s.w_slow+s.w_fast,before);self.assertAlmostEqual(a['actual_slow_l1'],a['actual_fast_l1'],places=6)
    def test_saturated_tag_not_equivalent_to_transfer(self):
        s=self.make();s.w_slow.fill_(s._slow_weight_bounds()[1]);before=s.tag.clone();stats,a=audited_capture(s,torch.ones(3),.1)
        self.assertEqual(a['consumed_without_transfer'],0);self.assertEqual(a['transferred_synapses'],0);self.assertEqual(stats['applied_transfer_l1'],0.)
        self.assertTrue(torch.equal(before,s.tag))
    def test_zero_capture_does_not_consume_tags(self):
        s=self.make();stats,a=audited_capture(s,torch.ones(3),0.)
        self.assertEqual(a['eligible_tags'],6);self.assertEqual(a['consumed_tags'],0);self.assertEqual(a['actual_slow_l1'],0.)
    def test_invalid_before_mutation(self):
        s=self.make();before=s.tag.clone()
        for cue,f in [(torch.ones(4),.1),(torch.ones(3),float('nan')),(torch.tensor([1.,float('nan'),0.]),.1)]:
            with self.assertRaises(ValueError):audited_capture(s,cue,f)
        self.assertTrue(torch.equal(before,s.tag))
    def test_driver_audit_does_not_change_capture(self):
        def run(enabled):
            c=reduced(2489);c.scco_metabolic_mode='calcium';c.life.cfg.replay_audit_enabled=enabled;c.life.sleep_report={};cue=torch.ones(64)
            out=c.life.tick(c,cue);c.life.record_credit(c,cue,out,1.)
            # Unit fixture only: positive tagged fast weights and admission chemistry.
            for col in c.moe_cortex.columns:col.w_ff.tag.copy_(col.w_ff.mask);col.w_ff.w_fast.copy_(col.w_ff.mask.float()*.1)
            c.chemistry.request_sleep();c.chemistry.zone_atp.fill_(1.);c.chemistry.zone_ado.zero_();c.life.previous_load.zero_();c.life.previous_ca=0.;c.life.last_replay_ms=-1000.
            c.life.tick(c,torch.zeros(64));self.assertEqual(c.life.replay_events,1)
            return c
        a=run(False);b=run(True)
        for x,y in zip(a.moe_cortex.columns,b.moe_cortex.columns):
            for name in ('w_slow','w_fast','tag'):self.assertTrue(torch.equal(getattr(x.w_ff,name),getattr(y.w_ff,name)))
        self.assertEqual(a.life.sleep_report['cortical_tagged_replay'],b.life.sleep_report['cortical_tagged_replay'])
        audit=b.life.sleep_report['cortical_tagged_replay_audit'];self.assertGreater(audit['transferred_synapses'],0);self.assertEqual(audit['changes_outside_cue'],0)
if __name__=='__main__':unittest.main()
