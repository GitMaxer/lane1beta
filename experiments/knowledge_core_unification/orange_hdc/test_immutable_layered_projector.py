import unittest,torch
from native_flat_scope import t_sha
from layered_projector import Layer,Private
from immutable_layered_projector import Prepared,prepare,score
class Immutable(unittest.TestCase):
 def test_snapshot_and_cross_generation(self):
    base=torch.zeros(256,50257);b=t_sha(base);sc=torch.tensor([0,5]);sv=torch.ones(516,2);pc=torch.tensor([5,12,50256]);pv=torch.zeros(516,3);pv[0,-1]=-0.
    sh=Layer.build(b,7,sc,sv);owner=object();pr=Private.build(owner,'src','a'*64,sh,pc,pv);p=prepare(base,sh,pr,owner,'src','a'*64)
    receipt=(owner,'src','a'*64,7,sh.sha);f=torch.randn(516);ref=score(p,f,lambda:receipt)
    self.assertEqual(p.logical_bytes,256*50257*4+4*2072)
    with self.assertRaises((ValueError,RuntimeError)):score(Prepared(),f,lambda:receipt)
    with self.assertRaises((AttributeError,TypeError)):p.base_blob=b'bad'
    base[0,0]=2;sh.values[0,0]=3;pr.values[0,0]=4
    self.assertTrue(torch.equal(ref.view(torch.int32),score(p,f,lambda:receipt).view(torch.int32)))
    for bad in ((owner,'src','a'*64,8,sh.sha),(object(),'src','a'*64,7,sh.sha),(owner,'src','b'*64,7,sh.sha),None):
      with self.assertRaises((ValueError,RuntimeError)):score(p,f,lambda:bad)
    calls=iter((receipt,None))
    with self.assertRaises((ValueError,RuntimeError)):score(p,f,lambda:next(calls))
