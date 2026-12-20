import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.scco.episodic_responsibility import EpisodeLedger
from ziwago.scco.transactional_credit import TransactionalCredit

class TransactionalTests(unittest.TestCase):
    def fixture(self):
        s=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign='exc'))
        s.w_fast.zero_();s.w_slow.fill_(.25);s.tag.fill_(1.)
        return s
    def recorded(self):
        s=self.fixture(); t=TransactionalCredit([s],[0])
        token=t.begin(0,0,[0]);s.w_fast[0,0]=.25;s.w_fast[1,1]=.125
        t.commit(token,1,1.,[0]);return s,t
    def test_commit_once_and_wrong_token(self):
        s,t=self.recorded(); before=t.ledger.report()
        with self.assertRaises(ValueError):t.commit(object(),1,1.,[0])
        with self.assertRaises(ValueError):t.begin(0,1,[0])
        self.assertEqual(t.ledger.report(),before)
    def test_abort_does_not_restore_host_but_drops_attribution(self):
        s,t=self.recorded();token=t.begin(1,1,[0]);s.w_fast[0,0]=.5
        t.abort(token,2,[0]);self.assertEqual(t.ledger.count,0)
        self.assertEqual(float(s.w_fast[0,0]),.5)
        with self.assertRaises(ValueError):t.begin(1,2,[0])
        with self.assertRaises(ValueError):t.commit(token,3,1.,[0])
    def test_generation_invalidates_same_value_aba(self):
        s,t=self.recorded();s.mask[0,0]=False;s.mask[0,0]=True
        with self.assertRaises(ValueError):t.capture(0,0,1,[1],[torch.ones(3)])
        self.assertEqual(t.notify_generations(1,[1]),1);self.assertEqual(t.ledger.count,0)
        self.assertEqual(t.capture(0,0,1,[1],[torch.ones(3)])['transfers'],0)
    def test_expired_capture_rejected(self):
        s,t=self.recorded();old=t.ledger.report()
        with self.assertRaises(ValueError):t.capture(0,0,5000,[0],[torch.ones(3)])
        self.assertEqual(t.ledger.report(),old)
    def test_capture_rollback_after_actual_mutation(self):
        s,t=self.recorded();old=t._payload();f=s.w_fast.clone();w=s.w_slow.clone();real=EpisodeLedger.capture
        def fail(l,*a,**kw):
            result=real(l,*a,**kw);self.assertGreater(result['transfers'],0);raise RuntimeError('injected')
        with patch.object(EpisodeLedger,'capture',fail):
            with self.assertRaises(RuntimeError):t.capture(0,0,1,[0],[torch.ones(3)],.5)
        self.assertEqual(t._payload(),old);self.assertTrue(torch.equal(f,s.w_fast));self.assertTrue(torch.equal(w,s.w_slow))
        self.assertEqual(t.capture(0,0,1,[0],[torch.ones(3)],.5)['transfers'],2)
        with self.assertRaises(ValueError):t.capture(0,0,1,[0],[torch.ones(3)],.5)
    def test_save_reload_and_binding(self):
        s,t=self.recorded();t.capture(7,0,1,[0],[torch.ones(3)],.25)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.json';t.save(p,1,[0]);c=copy.deepcopy(s);u=TransactionalCredit.load(p,[c],1,[0]);self.assertEqual(t._payload(),u._payload())
            with self.assertRaises(ValueError):u.capture(7,0,1,[0],[torch.ones(3)])
            self.assertEqual(t.capture(8,0,1,[0],[torch.ones(3)],.5),u.capture(8,0,1,[0],[torch.ones(3)],.5));self.assertEqual(t._payload(),u._payload())
            c.w_fast[0,0]+=.01
            with self.assertRaises(ValueError):TransactionalCredit.load(p,[c],1,[0])
            with self.assertRaises(ValueError):TransactionalCredit.load(p,[s],2,[0])
    def test_bad_checkpoint_allocation(self):
        s,t=self.recorded()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.json';t.save(p,1,[0]);x=json.loads(p.read_text());x['contacts'][0][2][0][1]=100.;p.write_text(json.dumps(x))
            with self.assertRaises(ValueError):TransactionalCredit.load(p,[s],1,[0])
    def test_pending_save_and_clock(self):
        s,t=self.recorded();token=t.begin(1,1,[0])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):t.save(Path(d)/'x.json',1,[0])
        with self.assertRaises(ValueError):t.commit(token,1,1.,[0])
        t.abort(token,2,[0]);
        with self.assertRaises(ValueError):t.begin(2,1,[0])
    def test_generation_only_invalidates_affected_zone(self):
        a,b=self.fixture(),self.fixture();t=TransactionalCredit([a,b],[0,0]);q=t.begin(0,0,[0,0]);a.w_fast[0,0]=.25;b.w_fast[0,0]=.25;t.commit(q,1,1.,[0,0]);t.notify_generations(1,[0,1]);self.assertEqual(set(t.ledger.claims),{(0,0,0)})
    def test_failed_save_keeps_clock_and_file(self):
        s,t=self.recorded();old=t._payload()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.json';t.save(p,1,[0]);data=p.read_bytes()
            with patch('ziwago.scco.transactional_credit.os.replace',side_effect=OSError('injected')):
                with self.assertRaises(OSError):t.save(p,2,[0])
            self.assertEqual(p.read_bytes(),data);self.assertEqual(t._payload(),old)
    def test_native_aba_requires_generation_increment(self):
        s=GenesisSynapse(1,1,USSynapseCfg(density=1.,sign='exc'))
        s.w_fast.zero_();s.w_slow.zero_();s.tag.fill_(1.)
        t=TransactionalCredit([s],[0]);q=t.begin(0,0,[0]);s.w_fast[0,0]=.01;t.commit(q,1,1.,[0])
        f,w,m,tag=[x.clone() for x in (s.w_fast,s.w_slow,s.mask,s.tag)]
        s.tag.zero_();s.spine_age.fill_(100.);s.spine_health.zero_();s.enable_scaffold=False
        pruned,sprouted=s.structural_plasticity(prune_thresh=1.,max_frac=1.)
        self.assertEqual((pruned,sprouted),(1,1));self.assertTrue(torch.equal(m,s.mask))
        s.w_fast.copy_(f);s.w_slow.copy_(w);s.tag.copy_(tag)
        with self.assertRaises(ValueError):t.capture(0,0,1,[0],[torch.ones(1)])
        with self.assertRaises(ValueError):t.notify_generations(1,[0])
        t.notify_generations(1,[1]);self.assertEqual(t.ledger.count,0)
        self.assertEqual(t.capture(0,0,1,[1],[torch.ones(1)])['transfers'],0)
