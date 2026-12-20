import unittest
from types import SimpleNamespace
import torch
from test_scco_integration import reduced, differences
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse, SCAFFOLD_HARD
from ziwago.organism.integrated import IntegrationConfig
from ziwago.scco.replay_qualification import preview_capture, qualified_capture, select_capture
from ziwago.scco.tagged_audit import audited_capture

class ReplayQualificationTests(unittest.TestCase):
    def make(self,sign='exc'):
        s=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
        s.w_slow.fill_(.3 if sign=='exc' else -.3);s.w_fast.fill_(.2 if sign=='exc' else -.2);s.tag.fill_(1.)
        return s
    def test_preview_and_capture_signed(self):
        for sign in ('exc','inh'):
            s=self.make(sign);s.mask[1,0]=False;s.w_fast[0,1]=0
            cue=torch.tensor([1.,1.,0.]);before=[x.clone() for x in (s.w_slow,s.w_fast,s.tag)]
            count,amount=preview_capture(s,cue,.1)
            self.assertEqual(count,2)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,(s.w_slow,s.w_fast,s.tag))))
            st,a=audited_capture(s,cue,.1,capture_fn=qualified_capture)
            self.assertEqual(a['transferred_synapses'],count);self.assertEqual(a['consumed_without_transfer'],0)
            self.assertAlmostEqual(st['applied_transfer_l1'],amount,places=7)
            self.assertEqual(float(s.tag[0,1]),1.)
            torch.testing.assert_close(s.w_slow+s.w_fast,before[0]+before[1]);self.assertEqual(a['changes_outside_cue'],0)
    def test_saturated_and_zero_factor_preserve(self):
        s=self.make();s.w_slow.fill_(s._slow_weight_bounds()[1]);old=s.tag.clone()
        for f in (0.,.1):
            self.assertEqual(preview_capture(s,torch.ones(3),f),(0,0.))
            self.assertEqual(qualified_capture(s,torch.ones(3),f)['matching_synapses'],0)
            self.assertTrue(torch.equal(old,s.tag))

    def test_qualified_capture_obeys_hard_pinned_and_learning_protection(self):
        s = self.make()
        s.enable_scaffold = True
        s.scaffold_state[0, 0] = SCAFFOLD_HARD
        s.pinned_block_mask = torch.zeros_like(s.mask)
        s.pinned_block_mask[1, 1] = True
        before = (s.w_slow.clone(), s.w_fast.clone(), s.tag.clone())

        result = qualified_capture(s, torch.ones(3), .5)

        assert result["matching_synapses"] == int(s.mask.sum()) - 2
        for row, col in ((0, 0), (1, 1)):
            assert s.w_slow[row, col] == before[0][row, col]
            assert s.w_fast[row, col] == before[1][row, col]
            assert s.tag[row, col] == before[2][row, col]
        assert s.w_slow[0, 1] != before[0][0, 1]

        s.learning_enabled = False
        frozen = (s.w_slow.clone(), s.w_fast.clone(), s.tag.clone())
        blocked = qualified_capture(s, torch.ones(3), .5)
        assert blocked["matching_synapses"] == 0
        assert all(torch.equal(old, new) for old, new in zip(
            frozen, (s.w_slow, s.w_fast, s.tag)))
    def test_select_priority_ready(self):
        s=self.make();s.w_fast[:,0]=0
        q=[dict(priority=9,columns=[dict(id=0,pre=torch.tensor([1.,0.,0.]))]),dict(priority=1,columns=[dict(id=0,pre=torch.tensor([0.,1.,0.]))])]
        i,stats=select_capture([SimpleNamespace(w_ff=s)],q,.1)
        self.assertEqual(i,1);self.assertEqual(stats['records_checked'],2);self.assertEqual(stats['synapse_checks'],1);self.assertEqual(stats['cue_checks'],2);self.assertEqual(len(q),2)
        self.assertIsNone(select_capture([SimpleNamespace(w_ff=s)],q,0.)[0])
    def test_profile_matches_direct_previews(self):
        g=torch.Generator().manual_seed(7)
        for sign in ('exc','inh'):
            s=self.make(sign)
            s.w_fast.mul_(torch.rand(s.w_fast.shape,generator=g).round())
            cues=[torch.randint(0,2,(3,),generator=g).float() for _ in range(10)]
            q=[dict(priority=float(i),columns=[dict(id=0,pre=cue)]) for i,cue in enumerate(cues)]
            ready=[i for i,cue in enumerate(cues) if preview_capture(s,cue,.1)[1]>0]
            index,stats=select_capture([SimpleNamespace(w_ff=s)],q,.1)
            self.assertEqual(index,max(ready) if ready else None)
            if ready:self.assertAlmostEqual(stats['predicted_l1'],preview_capture(s,cues[index],.1)[1],places=6)
    def test_invalid(self):
        with self.assertRaises(ValueError): IntegrationConfig(replay_qualification_enabled=1)
        s=self.make();old=s.tag.clone()
        with self.assertRaises(ValueError):qualified_capture(s,torch.ones(4),.1)
        self.assertTrue(torch.equal(old,s.tag))
    def test_driver_scan_noop_retains_queue(self):
        c=reduced(2503);c.life.cfg.replay_qualification_enabled=True;c.life.sleep_report={};cue=torch.ones(64)
        out=c.life.tick(c,cue);c.life.record_credit(c,cue,out,1.)
        for col in c.moe_cortex.columns:col.w_ff.tag.copy_(col.w_ff.mask);col.w_ff.w_fast.zero_()
        c.chemistry.request_sleep();c.life.last_replay_ms=-1000.;c.life.last_replay_scan_ms=-1000.
        c.life.tick(c,torch.zeros(64));self.assertEqual(c.life.replay_events,0);self.assertEqual(len(c.life.replay),1)
        c.life.tick(c,torch.zeros(64));self.assertEqual(c.life.sleep_report['cortical_replay_qualification']['scans'],1)
        # Fixture: new transfer becomes possible; a later scan admits it.
        for col in c.moe_cortex.columns:col.w_ff.w_fast.copy_(col.w_ff.mask.float()*.1)
        c.life.last_replay_scan_ms=-1000.;c.life.cfg.replay_audit_enabled=True
        c.life.tick(c,torch.zeros(64));self.assertEqual(c.life.replay_events,1);self.assertEqual(len(c.life.replay),0)
        self.assertGreater(c.life.sleep_report['cortical_tagged_replay_audit']['transferred_synapses'],0)
        self.assertEqual(c.life.sleep_report['cortical_tagged_replay_audit']['consumed_without_transfer'],0)
if __name__=='__main__':unittest.main()
