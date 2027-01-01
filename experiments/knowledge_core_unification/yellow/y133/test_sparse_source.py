import torch
import pytest
from sparse_source_bank import SparseSourceBank

def test_exact_source_score_and_global_reconstruction():
 gen=torch.Generator().manual_seed(7);base=torch.randn(128,12,generator=gen)*.01;B=SparseSourceBank(base,list(range(10)));prev=base.clone()
 for sid,ix in [(3,[1,5,10,20]),(5,[5,6,9,10])]:
  new=prev.clone();new[ix,:10]+=torch.randn(len(ix),10,generator=gen)*.02;B.append(sid,prev,new);prev=new
 B.verify(prev);code=torch.zeros(128);code[[1,4,5,9,30]]=torch.tensor([.2,.1,.3,.2,.1])
 for sid in (3,5):
  for scale in (.3,1.,1.7):
   full=base.double();full[B.rows[sid]]+=scale*B.delta[sid];full=full.float();rows=torch.nonzero(code).flatten()
   expected=12.*(code[rows]@full[:, :10].index_select(0,rows))
   actual,ix,n=B.score(sid,code,12.,scale);assert torch.equal(expected,actual)and torch.equal(rows,ix)
 assert B.bytes()<2*base.numel()*8
def test_reject_duplicate_and_unwitnessed_source():
 base=torch.zeros(128,8);B=SparseSourceBank(base,list(range(8)));a=base.clone();a[1,2]=.01;B.append(2,base,a)
 with pytest.raises(ValueError):B.append(2,a,base)
 with pytest.raises(ValueError):B.score(3,torch.ones(128),12.)
