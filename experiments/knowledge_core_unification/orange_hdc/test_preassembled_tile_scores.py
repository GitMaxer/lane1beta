import torch,unittest
from native_flat_scope import t_sha
from layered_projector import Layer,Private
from immutable_layered_projector import prepare,score as previous
from preassembled_tile_scores import prepare as tiles,score,Tiles
class Preassembled(unittest.TestCase):
 def test_full_signed_zero_tail_and_scope(self):
    v=torch.randn(256,50257);sh=Layer.build(t_sha(v),2,torch.tensor([0,5,16,31]),torch.randn(516,4));owner=object();pr=Private.build(owner,'s','a'*64,sh,torch.tensor([5,12,50256]),torch.randn(516,3));pr.values[0,2]=-0.
    # mutation to validated input must refuse
    with self.assertRaises((ValueError,RuntimeError)):prepare(v,sh,pr,owner,'s','a'*64)
    pv=pr.values.clone();pr=Private.build(owner,'s','a'*64,sh,torch.tensor([5,12,50256]),pv);p=prepare(v,sh,pr,owner,'s','a'*64);t=tiles(p);rec=(owner,'s','a'*64,2,sh.sha)
    for f in (torch.randn(516),torch.zeros(516)):
      self.assertTrue(torch.equal(score(t,f,lambda:rec).view(torch.int32),previous(p,f,lambda:rec).view(torch.int32)))
    with self.assertRaises((ValueError,RuntimeError)):score(Tiles(),torch.zeros(516),lambda:rec)
    calls=iter((rec,None))
    with self.assertRaises((ValueError,RuntimeError)):score(t,torch.zeros(516),lambda:next(calls))
