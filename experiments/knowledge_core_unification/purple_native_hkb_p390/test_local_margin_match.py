import unittest,torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.column import _column_learn
from .local_margin_match import calibrate,state_pin
class TestNativeShadowMatch(unittest.TestCase):
 def test_symmetric_real_writer_shadow_and_actual_commit(self):
  syn=GenesisSynapse(8,4,USSynapseCfg(density=1.),seed=101)
  syn.mask.fill_(True);syn.w_slow.fill_(.15);syn.w_fast.zero_()
  err=torch.zeros(1,4);pre=torch.full((1,8),.6);post=torch.zeros(1,4)
  cand=torch.tensor([[.05,.03,.01,0.]])
  eligible=torch.ones_like(cand,dtype=torch.bool);pin=state_pin(syn)
  a,b,r=calibrate(syn,_column_learn,err,pre,post,(1.,),{},cand,eligible)
  self.assertEqual(state_pin(syn),pin);self.assertTrue(r['live_rng_unchanged'])
  self.assertTrue(r['admitted'],r)
  self.assertEqual(r['candidate_marginal']['sites'],r['chosen_marginal']['sites'])
  _column_learn(syn,err+a,pre,post,1.);self.assertEqual(state_pin(syn),r['candidate_pin'])
 def test_external_clock_receipt_and_matched_live_sham(self):
  syn=GenesisSynapse(8,4,USSynapseCfg(density=1.),seed=103)
  syn.mask.fill_(True);syn.w_slow.fill_(.15);syn.w_fast.zero_();syn.externally_clocked=True
  err=torch.zeros(1,4);pre=torch.full((1,8),.6);post=torch.zeros(1,4)
  syn.advance_time(dt=1.,s_pre=pre,s_post=post,decay_weights=False,plasticity_enabled=True,spend_resource=True)
  gate=(torch.ones_like(pre),torch.ones_like(post));kw=dict(da_phasic=.3,transmission_gate=gate)
  cand=torch.tensor([[.045,.025,.015,0.]])
  eligible=torch.ones_like(cand,dtype=torch.bool);pin=state_pin(syn)
  a,b,r=calibrate(syn,_column_learn,err,pre,post,(1.,),kw,cand,eligible)
  self.assertEqual(state_pin(syn),pin);self.assertTrue(r['admitted'],r)
  self.assertEqual(r['candidate_marginal']['sites'],r['chosen_marginal']['sites']);self.assertTrue(r['marginal_norm_match'])
  _column_learn(syn,err+b,pre,post,1.,**kw);self.assertEqual(state_pin(syn),r['sham_pin'])
 def test_zero_candidate_rejects_without_live_state_change(self):
  syn=GenesisSynapse(8,4,USSynapseCfg(),seed=102);err=torch.zeros(1,4);pre=torch.ones(1,8);post=torch.zeros(1,4)
  zero=torch.zeros_like(err);pin=state_pin(syn)
  a,b,r=calibrate(syn,_column_learn,err,pre,post,(1.,),{},zero,torch.ones_like(zero,dtype=torch.bool))
  self.assertFalse(r['admitted']);self.assertEqual(state_pin(syn),pin);self.assertFalse(bool(a.any()or b.any()))
if __name__=='__main__':unittest.main()
