import unittest
import torch
from native_flat_scope import t_sha
from native_synaptic_bank import BankPermit
from cached_native_synaptic_bank import CachedExactSynapticBank,reconstructed_sha
from test_native_synaptic_bank import Bank
from local_margin_credit import CreditPolicy
class Cache(unittest.TestCase):
    def test_exact_framing_signed_zero(self):
        x=torch.randn(17,89);cols=torch.tensor([1,4,43]);v=x[:,cols].clone();v[0,0]=-0.
        y=x.clone();y[:,cols]=v;self.assertEqual(reconstructed_sha(x,cols,v),t_sha(y))
    def test_actual_cached_and_corruption(self):
        m,a,l=Bank().fixture();base=l.w_projector;root=t_sha(base);b=CachedExactSynapticBank(l)
        p=BankPermit(l,'A','obsA',0,'a'*64,'b'*64,object());q=BankPermit(l,'B','obsB',0,'c'*64,'d'*64,object())
        with b.scope('A',p,lambda:p,writing=True)as w:
            l.predict(a,l.token_ids)
            with CreditPolicy('waterfill',cap=256).scope(l,50256):r=l.learn(a,102,l.token_ids)
            self.assertTrue(r['updated'])
        old=b.banks['A'][2][2];work=b._work
        with b.scope('A',p,lambda:p)as w:self.assertIs(w,work);self.assertEqual(t_sha(w),old)
        with b.scope('B',q,lambda:q)as w:self.assertEqual(t_sha(w),root)
        with b.scope('A',p,lambda:p)as w:self.assertEqual(t_sha(w),old)
        self.assertEqual(b.reuse_count,1);self.assertEqual(b.switch_count,2);self.assertIs(l.w_projector,base)
        b._work[0,0]+=1
        with self.assertRaises(RuntimeError):
            with b.scope('A',p,lambda:p):pass
        self.assertEqual(t_sha(base),root);self.assertIsNone(b._work)
        with b.scope('A',p,lambda:p)as w:self.assertEqual(t_sha(w),old)
        b.close()
