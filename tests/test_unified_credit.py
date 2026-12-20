import unittest
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.scco.local_credit import LocalCredit
from ziwago.scco.unified_credit import (
    FunctionalEvaluation, UnifiedCredit, ablate_share, physical_binding,
)

class UnifiedTests(unittest.TestCase):
    def fixture(self,**kw):
        torch.manual_seed(4)
        s=GenesisSynapse(4,4,USSynapseCfg(density=1.,sign='exc'))
        s.w_fast.zero_();s.w_slow.fill_(.25);s.tag.fill_(1.);s.enable_scaffold=False;s.externally_clocked=True
        operator_state={'fingerprint':'decoder-v1'}
        u=UnifiedCredit(LocalCredit([s],[0]),2,
                        operator_binding=lambda:operator_state['fingerprint'],**kw)
        u._test_operator_state=operator_state
        return s,u
    def test_functional_review_requires_operator_fingerprint(self):
        s,_=self.fixture()
        with self.assertRaisesRegex(TypeError,'operator_binding'):
            UnifiedCredit(LocalCredit([s],[0]),2)
    def acquire(self,s,u,e=0,t=0,target=0):
        q=u.begin(e,t);x=torch.ones(1,4);y=torch.ones(1,4)
        s.learn(y*.4,x,y,1.,da_phasic=.3)
        logits=torch.tensor([.1,.2]);self.assertEqual(u.predict(q,t+1,logits),1);logits.fill_(42.)
        r,_=u.confirm(q,t+1,target,[torch.ones(4)]);self.assertEqual(r.action,1)
        self.assertAlmostEqual(r.loss,float(-torch.tensor([.1,.2],dtype=torch.float64).log_softmax(0)[target]),places=7)
        self.assertGreater(u.credit.ledger.mass(e),0.)
        return r
    def physical_review(self,s,u,informative=True,tick=1):
        # Actual learned FF contribution, fixed deliberately sensitive direct head.
        # Not a host decoder: controlled positive and null interventions.
        def evaluate(e):
            f=s.w_fast.clone()
            try:
                if e is not None:ablate_share(u.credit,e)
                margin=100*float(s.w_fast.sum()) if informative else 0.
                a=float(torch.nn.functional.softplus(torch.tensor(-margin,dtype=torch.float64)))
                return FunctionalEvaluation((a,)*4,(True,)*4)
            finally:s.w_fast.copy_(f)
        return u.review(tick,4,1,evaluate)
    def test_receipt_requires_prediction(self):
        s,u=self.fixture();q=u.begin(0,0)
        with self.assertRaises(ValueError):u.confirm(q,1,0,[torch.ones(4)])
        u.abort(q,1)
        with self.assertRaises(ValueError):u.review(1,4,1,lambda e:[1.]*4)
    def test_fixed_physical_ablations_select_and_capture(self):
        s,u=self.fixture();r=self.acquire(s,u);self.assertEqual(r.reward,-1.)
        # A wrong original prediction can nevertheless yield a useful acquired contribution.
        before=s.w_fast.clone();total=s.w_slow+s.w_fast;b=physical_binding(u.credit)
        result=self.physical_review(s,u);self.assertEqual(result['selected'],0);self.assertEqual(result['virtual_ticks'],8)
        self.assertEqual(physical_binding(u.credit),b)
        self.assertIsNone(u.sleep_tick(2,'awake',.9,.1));self.assertIsNone(u.sleep_tick(3,'nrem',.64,.1));self.assertIsNone(u.sleep_tick(4,'nrem',.8,.36))
        event=u.sleep_tick(5,'nrem',.8,.1);self.assertEqual(event['status'],'captured');self.assertGreater(event['transfers'],0)
        self.assertTrue(torch.allclose(total,s.w_slow+s.w_fast,atol=1e-7,rtol=0.));self.assertFalse(torch.equal(before,s.w_fast))
        self.assertIsNone(u.sleep_tick(6,'nrem',.9,.1))
        with self.assertRaises(ValueError):u.sleep_tick(6,'nrem',.9,.1)
        with self.assertRaises(ValueError):u.review(6,4,1,lambda e:[1.]*4)
    def test_no_gain_no_proposal(self):
        s,u=self.fixture();self.acquire(s,u);r=self.physical_review(s,u,False)
        self.assertIsNone(r['selected']);self.assertIsNone(u.sleep_tick(2,'nrem',.9,.1))
    def test_binding_changed_declines_capture(self):
        s,u=self.fixture();self.acquire(s,u);self.physical_review(s,u)
        s.w_slow[0,0]+=.01;f=s.w_fast.clone();w=s.w_slow.clone()
        self.assertEqual(u.sleep_tick(2,'nrem',.8,.1)['status'],'stale_binding')
        self.assertTrue(torch.equal(f,s.w_fast));self.assertTrue(torch.equal(w,s.w_slow))
    def test_downstream_operator_change_invalidates_proposal(self):
        s,u=self.fixture();self.acquire(s,u);self.physical_review(s,u)
        u._test_operator_state['fingerprint']='decoder-v2'
        before_fast=s.w_fast.clone();before_slow=s.w_slow.clone()
        event=u.sleep_tick(2,'nrem',.8,.1)
        self.assertEqual(event['status'],'stale_functional_binding')
        self.assertTrue(torch.equal(before_fast,s.w_fast))
        self.assertTrue(torch.equal(before_slow,s.w_slow))
    def test_eventless_baseline_cannot_receive_functional_credit(self):
        s,u=self.fixture();self.acquire(s,u)
        result=u.review(1,4,1,lambda e:FunctionalEvaluation((None,)*4,(False,)*4))
        self.assertEqual(result['status'],'baseline_mesh_event_unavailable')
        self.assertIsNone(result['baseline_nll']);self.assertIsNone(result['selected'])
        self.assertEqual(result['baseline_eventful_rows'],0)
        self.assertIsNone(u.sleep_tick(2,'nrem',.8,.1))
    def test_eventless_ablation_is_ineligible_even_if_numeric_scores_are_attempted(self):
        s,u=self.fixture();self.acquire(s,u)
        def evaluate(episode):
            if episode is None:return FunctionalEvaluation((.4,)*4,(True,)*4)
            return FunctionalEvaluation((None,)*4,(False,)*4)
        result=u.review(1,4,1,evaluate)
        self.assertIsNone(result['selected'])
        self.assertEqual(result['candidates'][0]['status'],'mesh_event_unavailable')
        self.assertIsNone(result['candidates'][0]['gain'])
        self.assertIsNone(u.sleep_tick(2,'nrem',.8,.1))
    def test_review_rejects_legacy_losses_without_mesh_event_contract(self):
        s,u=self.fixture();self.acquire(s,u)
        with self.assertRaisesRegex(TypeError,'FunctionalEvaluation'):
            u.review(1,4,1,lambda e:[.5]*4)
    def test_shortlist_reports_unreviewed_available_episodes(self):
        s,u=self.fixture(max_candidates=1);self.acquire(s,u,e=0,t=0)
        self.acquire(s,u,e=1,t=2)
        result=self.physical_review(s,u,tick=4)
        self.assertEqual(result['tracked_episodes'],2)
        self.assertEqual(result['available_episodes'],2)
        self.assertEqual(result['shortlisted_candidates'],1)
        self.assertEqual(result['evaluated_candidates'],1)
        self.assertEqual(result['omitted_candidates'],1)
        self.assertEqual(result['unreviewed'],1)
    def test_budget_and_repeated_review(self):
        s,u=self.fixture(virtual_budget=7);self.acquire(s,u)
        r=u.review(1,4,1,lambda e:self.fail('budget should block evaluation'))
        self.assertEqual(r['virtual_ticks'],0);self.assertEqual(r['unreviewed'],1)
        with self.assertRaises(ValueError):u.review(1,4,1,lambda e:[1.]*4)
    def test_nonrestored_virtual_state_detected(self):
        s,u=self.fixture();self.acquire(s,u)
        def bad(e):s.w_slow[0,0]+=.01;return [1.]*4
        with self.assertRaisesRegex(RuntimeError,'did not restore FF/operator state'):u.review(1,4,1,bad)
        self.assertEqual(u.spent,4);self.assertIsNone(u.proposal)
    def test_expiry_and_cancel(self):
        s,u=self.fixture();self.acquire(s,u);self.physical_review(s,u)
        self.assertEqual(u.sleep_tick(5000,'awake',.9,.1)['status'],'expired');self.assertFalse(u.cancel_proposal())
    def test_callback_failure_charges_budget(self):
        s,u=self.fixture();self.acquire(s,u)
        def bad(e):raise RuntimeError('injected')
        with self.assertRaisesRegex(RuntimeError,'injected'):u.review(1,4,1,bad)
        self.assertEqual(u.spent,4);self.assertIsNone(u.proposal)
