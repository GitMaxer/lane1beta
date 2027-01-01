import unittest,torch
from layered_projector import merge,Layer,Private,score
from native_flat_scope import t_sha
class Layered(unittest.TestCase):
 def test_overlap_absolute_signed_zero_and_generation(self):
    base=torch.zeros(256,50257);b=t_sha(base);sc=torch.tensor([0,5,50256]);sv=torch.ones(516,3);pc=torch.tensor([5,12,50256]);pv=torch.zeros(516,3);pv[0,2]=-0.
    c,v=merge(sc,sv,pc,pv);self.assertEqual(c.tolist(),[0,5,12,50256]);self.assertTrue(torch.equal(v[:,1].view(torch.int32),pv[:,0].view(torch.int32)));self.assertTrue(torch.equal(v[:,-1].view(torch.int32),pv[:,-1].view(torch.int32)))
    shared=Layer.build(b,7,sc,sv);owner=object();p=Private.build(owner,'src','a'*64,shared,pc,pv);f=torch.randn(516);z,meta=score(f,base,shared,p,owner,'src','a'*64,lambda:owner)
    full=torch.zeros(516,50257);full[:,sc]=sv;full[:,pc]=pv;self.assertTrue(torch.equal(z.view(torch.int32),(f@full).view(torch.int32)));self.assertEqual(meta['union_columns'],4)
    other=Layer.build(b,8,sc,sv)
    with self.assertRaises((ValueError,RuntimeError)):score(f,base,other,p,owner,'src','a'*64,lambda:owner)
    with self.assertRaises((ValueError,RuntimeError)):score(f,base,shared,p,owner,'src','a'*64,lambda:None)
    with self.assertRaises((ValueError,RuntimeError)):score(f,base,shared,p,object(),'src','a'*64,lambda:owner)
