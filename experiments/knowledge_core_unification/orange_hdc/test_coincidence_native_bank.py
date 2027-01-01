import unittest
import torch
from nightlab_native_fixtures import fixture,controlled_inputs
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex.spiking_language import _PREDICTIONS
from native_synaptic_bank import ExactSynapticBank,BankPermit,reviewed_owner,owner_guard_fields
from local_margin_credit import CreditPolicy
from native_flat_scope import t_sha
from ziwago.organism.trainer_handoff import data_sha256
class CoincidenceBank(unittest.TestCase):
 def make(self,seed):
    c=fixture(seed,capacitance=.1,ff_strength=2.,dwell=6);l=c.spiking_language_loop;l.learning_enabled=True;l.ensure_tokens(tuple(range(50257)));l.representation_updates_enabled=False;l.mesh_synapse_updates_enabled=False
    out=c.life.present(c,controlled_inputs(1)[0],plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1]);out.language_onset=True
    return c,out,l
 def test_native_full_vocabulary_bank_exact(self):
    for seed in(19,23):
     c,a,l=self.make(seed);r,b,k=self.make(seed)
     self.assertTrue(reviewed_owner(l));g=owner_guard_fields(l);self.assertEqual(g['concrete_type'],'CoincidenceLanguageLoop');self.assertEqual(g['shape'],[516,50257]);self.assertFalse(g['pending'])
     base=l.w_projector;root=t_sha(base);bank=ExactSynapticBank(l);permit=BankPermit(l,'observed','src',0,'a'*64,'b'*64,object());p=CreditPolicy('waterfill',cap=256);q=CreditPolicy('waterfill',cap=256)
     self.assertTrue(torch.equal(base,k.w_projector))
     with bank.scope('observed',permit,lambda:permit,writing=True)as w:
      scores=l.predict(a,l.token_ids);ref=k.predict(b,k.token_ids);self.assertTrue(torch.equal(scores,ref));self.assertTrue(l.last_spike_nonzero)
      with p.scope(l,50256):out=l.learn(a,102,l.token_ids)
      with q.scope(k,50256):got=k.learn(b,102,k.token_ids)
      self.assertEqual(out,got);self.assertEqual(p.receipts,q.receipts);self.assertTrue(torch.equal(w,k.w_projector));self.assertTrue(out['updated'])
      self.assertEqual(data_sha256(c.moe_cortex.export_state_dict()),data_sha256(r.moe_cortex.export_state_dict()))
     self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root)
     with bank.scope('observed',permit,lambda:permit)as w:self.assertTrue(torch.equal(w,k.w_projector))
     self.assertTrue(bank.banks['observed'][0].numel()>0);bank.close()
 def test_unknown_architecture_subclass_and_pending_refusal(self):
    c,a,l=self.make(19);orig=l.architecture_id;l.architecture_id=l.SOURCE_CLOCK
    with self.assertRaises(RuntimeError):ExactSynapticBank(l)
    l.architecture_id=orig
    class Foreign(CoincidenceLanguageLoop):pass
    self.assertFalse(reviewed_owner(Foreign(c.moe_cortex)))
    l.predict(a,l.token_ids)
    try:
     with self.assertRaises(RuntimeError):ExactSynapticBank(l)
    finally:_PREDICTIONS.pop(l,None)
