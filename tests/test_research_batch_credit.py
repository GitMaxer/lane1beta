import torch
import pytest
from ziwago.research.batch_credit_factors import batch_factors,batch_hom,rank_approx
from tools.probes.deep_research_v_batch_credit import native_batch


def test_sample_alignment_is_not_outer_product_of_means():
    p=torch.tensor([[1.,0.],[0.,1.]])
    e=torch.tensor([[1.,-1.],[-1.,1.]])
    post=torch.ones_like(e)
    mask=torch.ones(2,2,dtype=torch.bool)
    l,r,a=batch_factors(p,e,post,torch.zeros(2),.5,ach=.5)
    h=batch_hom(l,r,mask)
    assert e.mean(0).count_nonzero()==0 and h.count_nonzero()==4
    with pytest.raises(ValueError):batch_factors(p,e,post,torch.zeros(2),.5,ach=.5,transmission_gate=(torch.ones(3,2),torch.ones(2,2)))


@pytest.mark.parametrize("mode",["none","broadcast","sample","closed"])
def test_native_batched_gated_exact(mode):
    rows=native_batch(641,4,mode)
    assert len(rows)==24 and all(r["exact_aged_add"] for r in rows)
    assert all(r["masked_norm"]==0 for r in rows)
    if mode=="closed":assert all(r["native_norm"]==0 for r in rows)
    assert max(r["absolute_error"] for r in rows if r["rank"]==4)<2e-6


def test_rank_approx_malformed_batch_rejected():
    with pytest.raises(ValueError):rank_approx(torch.ones(2),torch.ones(2),1)
    with pytest.raises(ValueError):rank_approx(torch.ones(2,2),torch.ones(3,2),1)
