import copy
import unittest
import torch
from test_scco_integration import reduced
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.scco.episodic_responsibility import EpisodeLedger, fast_snapshot

class EpisodeTests(unittest.TestCase):
    def make(self,sign='exc'):
        s=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
        s.w_fast.zero_();s.w_slow.fill_(.3 if sign=='exc' else -.3);s.tag.fill_(1.)
        return s
    def add(self,l,s,e,v,t=None):
        before=fast_snapshot([s]);s.w_fast[0,0]=v
        return l.record(e,e if t is None else t,1.,before,[s])
    def test_overlap_cancel_and_flip(self):
        l=EpisodeLedger();s=self.make()
        self.add(l,s,0,.2);self.add(l,s,1,.4);self.add(l,s,2,.1)
        self.assertAlmostEqual(l.mass(0),.05);self.assertAlmostEqual(l.mass(1),.05);self.assertEqual(l.mass(2),0)
        self.add(l,s,3,0);self.assertEqual(l.count,0)
        self.assertEqual(l.mass(),0)
    def test_capture_isolated_signed(self):
        for sign,p in [('exc',1),('inh',-1)]:
            l=EpisodeLedger();s=self.make(sign);self.add(l,s,0,p*.15);self.add(l,s,1,p*.4)
            before=(s.w_slow+s.w_fast).clone();old=l.mass(1);a=l.capture(0,[s],[torch.ones(3)],.5)
            self.assertEqual(a['transfers'],1);self.assertAlmostEqual(a['slow_l1'],.075,places=6)
            self.assertEqual(l.mass(1),old);self.assertAlmostEqual(l.mass(0),.075,places=6)
            self.assertTrue(bool(s.tag[0,0]));torch.testing.assert_close(s.w_fast+s.w_slow,before)
    def test_unobserved_change_does_not_get_inherited(self):
        s=self.make();l=EpisodeLedger();self.add(l,s,0,.2);s.w_fast[0,0]=.3
        self.add(l,s,1,.4);self.assertEqual(l.mass(0),0);self.assertAlmostEqual(l.mass(1),.1)
        s.w_fast[0,0]=.45;a=l.capture(1,[s],[torch.ones(3)]);self.assertEqual(a['transfers'],0);self.assertEqual(l.mass(),0)
    def test_bounds_and_expiration(self):
        s=self.make();l=EpisodeLedger(capacity=2,max_claims=2,per_episode=1,ttl=4)
        for e,v in enumerate([.1,.2,.3]):self.add(l,s,e,v)
        self.assertEqual(l.count,2);self.assertNotIn(0,l.receipts);self.assertAlmostEqual(l.mass(),.2)
        l.advance(7);self.assertEqual(l.count,0);self.assertEqual(len(l.receipts),0)
        self.assertAlmostEqual(float(s.w_fast[0,0]),.3)
    def test_saturated_or_wrong_cue_preserves(self):
        s=self.make();l=EpisodeLedger();self.add(l,s,0,.2);before=l.mass()
        self.assertEqual(l.capture(0,[s],[torch.zeros(3)])['transfers'],0)
        s.w_slow.fill_(s._slow_weight_bounds()[1]);self.assertEqual(l.capture(0,[s],[torch.ones(3)])['transfers'],0)
        self.assertEqual(l.mass(),before)
    def test_invalid_is_readonly(self):
        s=self.make();l=EpisodeLedger();self.add(l,s,0,.2);old=copy.deepcopy(l.report())
        with self.assertRaises(ValueError):l.record(0,1,1.,fast_snapshot([s]),[s])
        with self.assertRaises(ValueError):l.capture(0,[s],[torch.ones(4)])
        self.assertEqual(old,l.report())
    def test_real_host_receipts_readonly(self):
        c=reduced(2801);s=[col.w_ff for col in c.moe_cortex.columns];l=EpisodeLedger(per_episode=32,max_claims=64)
        cue=torch.ones(64);before=fast_snapshot(s);c.life.present(c,cue,plastic_override=True)
        state=fast_snapshot(s);l.record(0,int(c.chemistry.tick),1.,before,s)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(state,fast_snapshot(s))));self.assertLessEqual(l.count,32)
    def test_pruned_contact_invalidated(self):
        s=self.make();l=EpisodeLedger();self.add(l,s,0,.2);s.mask[0,0]=False
        self.assertEqual(l.capture(0,[s],[torch.ones(3)])['transfers'],0);self.assertEqual(l.mass(),0)
    def test_capture_respects_learning_flag_and_native_protection(self):
        for protection in ('learning_disabled','pinned'):
            with self.subTest(protection=protection):
                s=self.make();l=EpisodeLedger();self.add(l,s,0,.2)
                before_fast=s.w_fast.clone();before_slow=s.w_slow.clone();before_mass=l.mass()
                if protection=='learning_disabled':
                    s.learning_enabled=False
                else:
                    s.pinned_block_mask=torch.zeros_like(s.mask)
                    s.pinned_block_mask[0,0]=True
                blocked=l.capture(0,[s],[torch.ones(3)],.5)
                self.assertEqual(blocked['transfers'],0)
                self.assertTrue(torch.equal(before_fast,s.w_fast))
                self.assertTrue(torch.equal(before_slow,s.w_slow))
                self.assertAlmostEqual(l.mass(),before_mass)
                if protection=='learning_disabled':s.learning_enabled=True
                else:s.pinned_block_mask.zero_()
                allowed=l.capture(0,[s],[torch.ones(3)],.5)
                self.assertEqual(allowed['transfers'],1)
                self.assertLess(float(s.w_fast[0,0].abs()),float(before_fast[0,0].abs()))
    def test_seeded_accounting_invariant(self):
        g=torch.Generator().manual_seed(41)
        for sign,p in [('exc',1),('inh',-1)]:
            s=self.make(sign);l=EpisodeLedger(capacity=8,max_claims=16,per_episode=4,ttl=20)
            for e in range(80):
                b=fast_snapshot([s]);s.w_fast.add_(p*(torch.rand(s.w_fast.shape,generator=g)-.45)*.15).clamp_(*s._fast_weight_bounds())
                l.record(e,e,1.,b,[s])
                if e%3==0:
                    old=(s.w_slow+s.w_fast).clone();ep=next(iter(l.receipts));l.capture(ep,[s],[torch.ones(3)],.1)
                    torch.testing.assert_close(s.w_fast+s.w_slow,old)
                self.assertLessEqual(l.count,16);self.assertLessEqual(len(l.receipts),8)
                for (z,r,c),shares in l.claims.items():
                    f=float(s.w_fast[r,c]);self.assertEqual(l.expected[z,r,c],f)
                    self.assertTrue(all(v*f>0 for v in shares.values()))
                    self.assertLessEqual(sum(map(abs,shares.values())),abs(f)+1e-12)
