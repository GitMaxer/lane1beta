import torch
from ziwago.research.ca3_margin_gate import gated_storkey
from ziwago.research.storkey_ca3 import storkey_update

def test_local_margin_skip_only_after_stable_field_and_decay_kept():
    x=torch.tensor([1.,-1.]*4);w=torch.zeros(8,8)
    a,skip,m=gated_storkey(w,x);assert not skip and m==0
    b,skip,m=gated_storkey(a,x,decay=.9)
    assert skip and m>.25 and torch.equal(b,a*.9)
    sham,skip,_=gated_storkey(a,x,decay=.9,forced_skip=False)
    assert not skip and torch.equal(sham,storkey_update(a,x,decay=.9))
