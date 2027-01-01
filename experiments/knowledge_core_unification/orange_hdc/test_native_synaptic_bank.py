import unittest
import torch
from test_native_rehearsal_component import ActualCapture
from test_wave35_historical_dendritic_credit import sha
from ziwago.cortex.spiking_language import _PREDICTIONS
from local_margin_credit import CreditPolicy
from native_synaptic_bank import ExactSynapticBank,BankPermit
from native_flat_scope import t_sha

class Bank(unittest.TestCase):
    def fixture(self):
        # ActualCapture fixture creates a pending physical credit; discard only
        # this explicit preflight artifact before issuing new actual prediction.
        m,a,l=ActualCapture().fixture();_PREDICTIONS.pop(l,None)
        return m,a,l
    def test_exact_native_bank_vs_dense_and_scope(self):
        m,a,l=self.fixture();ref,b,k=self.fixture();self.assertEqual(sha(m),sha(ref))
        base=l.w_projector;root=t_sha(base);bank=ExactSynapticBank(l)
        x=BankPermit(l,'observed-new','observed',0,'a'*64,'b'*64,object());state=[x];supplier=lambda:state[0]
        p=CreditPolicy('waterfill',cap=256);q=CreditPolicy('waterfill',cap=256)
        with bank.scope('observed-new',x,supplier,writing=True)as w:
            scores=l.predict(a,l.token_ids)
            with p.scope(l,50256):out=l.learn(a,102,l.token_ids)
            kscore=k.predict(b,k.token_ids)
            with q.scope(k,50256):kout=k.learn(b,102,k.token_ids)
            self.assertTrue(torch.equal(scores,kscore));self.assertEqual(out,kout)
            self.assertEqual(p.receipts,q.receipts);self.assertTrue(torch.equal(w,k.w_projector))
            self.assertEqual(sha(m),sha(ref))
        self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root)
        self.assertGreater(len(bank.banks['observed-new'][0]),0)
        with bank.scope('observed-new',x,supplier)as w:self.assertTrue(torch.equal(w,k.w_projector))
        with self.assertRaises(RuntimeError):
            with bank.scope('another',x,supplier):pass
        y=BankPermit(l,'another','different',0,'c'*64,'d'*64,object())
        with bank.scope('another',y,lambda:y)as w:self.assertTrue(torch.equal(w,base))
        self.assertIs(l.w_projector,base);bank.close()

    def test_revocation_scope_restore(self):
        m,a,l=self.fixture();base=l.w_projector;root=t_sha(base);bank=ExactSynapticBank(l);x=BankPermit(l,'observed','observed',0,'a'*64,'b'*64,object());state=[x]
        with self.assertRaises(RuntimeError):
            with bank.scope('observed',x,lambda:state[0],writing=True):
                l.predict(a,l.token_ids);before=sha(m);state[0]=None
                try:l.learn(a,102,l.token_ids)
                except RuntimeError:
                    self.assertEqual(sha(m),before);raise
        self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root);self.assertNotIn(l,_PREDICTIONS);self.assertEqual(bank.banks,{})
        bank.close()
