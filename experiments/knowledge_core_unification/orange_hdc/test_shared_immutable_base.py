import unittest,torch
from native_flat_scope import t_sha
from layered_projector import Layer,Private
from immutable_layered_projector import prepare_base,prepare_shared,unique_logical_bytes,score,PreparedBase
class SharedImmutable(unittest.TestCase):
 def test_multiple_source_handle_base_identity(self):
    base=torch.zeros(256,50257);b=t_sha(base);sh=Layer.build(b,7,torch.tensor([5]),torch.ones(516,1));h=prepare_base(base);owner=object()
    pa=Private.build(owner,'A','a'*64,sh,torch.tensor([],dtype=torch.int64),torch.empty(516,0))
    pb=Private.build(owner,'B','b'*64,sh,torch.tensor([7]),torch.ones(516,1))
    ha=prepare_shared(h,sh,pa,owner,'A','a'*64);hb=prepare_shared(h,sh,pb,owner,'B','b'*64)
    self.assertEqual(unique_logical_bytes([ha,hb]),256*50257*4+3*2072)
    f=torch.randn(516);base[0,0]=4
    self.assertEqual(score(ha,f,lambda:(owner,'A','a'*64,7,sh.sha))[7].item(),0.)
    self.assertTrue(torch.equal(score(hb,f,lambda:(owner,'B','b'*64,7,sh.sha))[7:8],score(ha,f,lambda:(owner,'A','a'*64,7,sh.sha))[5:6]))
    with self.assertRaises((ValueError,RuntimeError)):prepare_shared(PreparedBase(),sh,pb,owner,'B','b'*64)
    with self.assertRaises((ValueError,RuntimeError)):score(ha,f,lambda:(owner,'B','b'*64,7,sh.sha))
