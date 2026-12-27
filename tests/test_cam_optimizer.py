import torch
import pytest
from tools.probes.cam_research.cam_optimizer import compare_sll_optimizers


def test_small_matched_optimizer_comparison_real_full_vocab():
    g=torch.Generator().manual_seed(7);base=torch.randn(4,6,generator=g)
    base/=base.norm(dim=0);base[:,0]=0.;original=base.clone()
    x=torch.randn(8,4,generator=g);u=torch.randn(3,4,generator=g)
    y=torch.tensor([1,2,3,4,5,1,2,3]);z=torch.tensor([2,3,4]);mutable=torch.ones(6,dtype=torch.bool);mutable[-1]=False
    kw=dict(train_families=['train']*8,dev_families=['dev']*3,mutable_columns=mutable,source_anchor='a'*64,rank=2,steps=2,batch_size=4,chunk=3,seed=5,target_nll=5.)
    result=compare_sll_optimizers(base,x,y,u,z,**kw)
    assert result['train_positions_per_arm']==8 and result['source_restored'] and not result['release_permitted']
    assert torch.equal(base,original) and set(result['arms'])=={'adamw','sgd','rmsprop','muon'}
    for name,row in result['arms'].items():
        if name=='muon' and not hasattr(torch.optim,'Muon'):assert row['status'].startswith('unavailable')
        else:assert len(row['curve'])==2 and row['curve'][0]['dev_nll']>=0
    with pytest.raises(ValueError,match='family overlap'):compare_sll_optimizers(base,x,y,u,z,**{**kw,'dev_families':['train']*3})
