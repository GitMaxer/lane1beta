import copy
import tempfile
import unittest
from pathlib import Path
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.local_credit_hooks import ACTIVE
from ziwago.scco.local_credit import LocalCredit
from ziwago.scco.episodic_responsibility import EpisodeLedger, fast_snapshot


class LocalCreditTests(unittest.TestCase):
    def fixture(self, n=4):
        torch.manual_seed(4)
        s=GenesisSynapse(n,n,USSynapseCfg(density=1.,sign='exc'))
        s.w_fast.zero_();s.w_slow.fill_(.25);s.tag.fill_(1.);s.enable_scaffold=False
        s.externally_clocked=True
        return s

    def learn(self,s):
        x=torch.ones(1,s.n_pre);y=torch.ones(1,s.n_post)
        s.learn(y*.4,x,y,1.,da_phasic=.3)

    def test_exact_net_and_decay(self):
        s=self.fixture();l=LocalCredit([s],[0]);ref=EpisodeLedger()
        for e in range(3):
            b=fast_snapshot([s]);q=l.begin(e,2*e,[0]);self.learn(s)
            s.advance_time(1.,decay_weights=True)
            a=l.commit(q,2*e+2,.5,[0]);r=ref.record(e,2*e+2,.5,b,[s])
            self.assertEqual(l.ledger.claims,ref.claims);self.assertEqual(l.ledger.expected,ref.expected)
            self.assertAlmostEqual(a['observed_growth_l1'],r['observed_growth_l1'],places=12)
            self.assertLessEqual(a['initial_values_sampled'],s.w_fast.numel())
        self.assertIsNone(ACTIVE.get())

    def test_unobserved_write_rejected_and_abort(self):
        s=self.fixture();l=LocalCredit([s],[0]);q=l.begin(0,0,[0]);s.w_fast[0,0]=.2
        with self.assertRaises(RuntimeError):l.commit(q,1,.5,[0])
        l.abort(q,1,[0]);self.assertEqual(l.ledger.count,0);self.assertAlmostEqual(float(s.w_fast[0,0]),.2)
        self.assertIsNone(ACTIVE.get())

    def test_overflow_does_not_change_physical_update(self):
        s=self.fixture();b=copy.deepcopy(s);l=LocalCredit([s],[0],max_observed=2);q=l.begin(0,0,[0]);self.learn(s)
        with self.assertRaisesRegex(RuntimeError,'capacity'):l.commit(q,1,.5,[0])
        l.abort(q,1,[0]);self.learn(b);self.assertTrue(torch.equal(s.w_fast,b.w_fast));self.assertIsNone(ACTIVE.get())

    def test_native_aba_only_invalidates_contact(self):
        s=self.fixture();l=LocalCredit([s],[0]);q=l.begin(0,0,[0]);self.learn(s);l.commit(q,1,.5,[0]);self.assertEqual(l.ledger.count,16)
        old=l.ledger.claims.copy();s.w_slow[0,0]=0.;s.tag[0,0]=0.;s.spine_age[0,0]=100.;s.spine_health[0,0]=0.
        q=l.begin(1,1,[0]);p,n=s.structural_plasticity(prune_thresh=.1,max_frac=1/16);self.assertEqual((p,n),(1,1));self.assertTrue(bool(s.mask[0,0]))
        v=l.commit(q,2,.5,[0]);self.assertEqual(v['topology_events'],2);self.assertEqual(v['replaced_addresses'],1)
        self.assertEqual(l.ledger.claims,{k:v for k,v in old.items() if k!=(0,0,0)});self.assertEqual(l.ledger.count,15)
        # New contact is eligible in the next interval, not the old one.
        q=l.begin(2,2,[0]);self.learn(s);l.commit(q,3,.5,[0]);self.assertNotIn(0,l.ledger.claims.get((0,0,0),{}))

    def test_coactivity_sprout(self):
        s=self.fixture();s.mask[0,1]=False;s.w_fast[0,1]=0.;s.w_slow[0,1]=0.
        l=LocalCredit([s],[0]);q=l.begin(0,0,[0]);self.assertEqual(s.sprout_from_coactivity(torch.ones(4),torch.ones(4),target_density=1.),1)
        self.learn(s);r=l.commit(q,1,.5,[0]);self.assertEqual(r['replaced_addresses'],1);self.assertNotIn((0,0,1),l.ledger.claims)

    def test_persistence_and_capture(self):
        s=self.fixture();l=LocalCredit([s],[0]);q=l.begin(0,0,[0]);self.learn(s);l.commit(q,1,.5,[0])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'credit.json';l.save(p,1,[0]);b=copy.deepcopy(s);r=LocalCredit.load(p,[b],1,[0]);self.assertEqual(l._payload(),r._payload())
            self.assertEqual(l.capture(0,0,1,[0],[torch.ones(4)]),r.capture(0,0,1,[0],[torch.ones(4)]));self.assertEqual(l._payload(),r._payload())
            with self.assertRaises(ValueError):r.capture(0,0,1,[0],[torch.ones(4)])

    def test_nested_scope_forbidden(self):
        s=self.fixture();a=LocalCredit([s],[0]);b=LocalCredit([copy.deepcopy(s)],[0]);q=a.begin(0,0,[0]);
        with self.assertRaises(RuntimeError):b.begin(0,0,[0])
        a.abort(q,1,[0]);self.assertIsNone(ACTIVE.get())

    def test_support_optimization_captures_new_growth_and_skips_decay(self):
        s=self.fixture();l=LocalCredit([s],[0]);ref=EpisodeLedger();before=fast_snapshot([s]);q=l.begin(0,0,[0])
        s.advance_time(1.,decay_weights=True);s.advance_time(1.,decay_weights=True)
        self.learn(s);s.advance_time(1.,decay_weights=True);self.learn(s)
        r=l.commit(q,5,.5,[0]);ref.record(0,5,.5,before,[s]);self.assertEqual(l.ledger.claims,ref.claims)
        self.assertEqual(r['skipped_decay_scans'],2);self.assertEqual(r['dense_mask_cells'],3*s.w_fast.numel())
