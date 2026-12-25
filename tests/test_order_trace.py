import pytest, torch
from ziwago.cognition.language.order_trace import ordered_prompt_geometry as ordered, cue_geometry, order_trace_receipt

def test_exact_legacy_and_fixed_order_collision():
    e=torch.eye(64); a=e[[1,2,3,4]]; b=e[[3,2,1,4]]
    q=a.sum(0)/a.sum(0).norm()
    assert torch.equal(a.sum(0),b.sum(0))
    assert ordered(q,a,alpha=0.) is q
    assert ordered(q,b,alpha=0.) is q
    x=ordered(q,a,alpha=.25); y=ordered(q,b,alpha=.25)
    assert not torch.allclose(x,y,atol=1e-5,rtol=0)
    assert torch.allclose(x.norm(),q.norm(),atol=1e-6)
    assert torch.equal(x,ordered(q,a,alpha=.25))

def test_fixed_stopword_weight_permutation_and_padding():
    e=torch.eye(64); a=e[[1,2,3,4]]; b=e[[1,3,2,4]]; weights=torch.tensor([3.5,.25,.25,3.8])
    q=(a*weights[:,None]).sum(0); assert torch.equal(q,(b*weights[:,None]).sum(0))
    assert not torch.allclose(ordered(q,a,alpha=.5),ordered(q,b,alpha=.5),atol=1e-5,rtol=0)
    padded=torch.cat([a[:2],e[[12,13]],a[2:]])
    assert torch.equal(ordered(q,a,alpha=.5),ordered(q,padded,alpha=.5,valid=torch.tensor([1,1,0,0,1,1],dtype=torch.bool)))
    assert ordered(q,a[:0],alpha=.5) is q
    z=torch.zeros_like(q); assert ordered(z,a,alpha=.5) is z

def test_validation_cues_receipt():
    q=torch.ones(64); a=torch.eye(64)[:3]
    for value in (float('nan'),-.01,.51):
        with pytest.raises(ValueError): ordered(q,a,alpha=value)
    with pytest.raises(ValueError): ordered(q,a*float('nan'))
    with pytest.raises(ValueError): ordered(q,a,valid=torch.ones(3))
    c=cue_geometry(torch.stack([q,-q])); assert c['cancellation_ratio']==0 and c['active_count']==2 and c['pairwise_cosine'][0][1]==pytest.approx(-1)
    assert cue_geometry(torch.zeros(2,64))['cancellation_ratio'] is None
    a=order_trace_receipt('a'*64,alpha=.1); b=order_trace_receipt('a'*64,alpha=.2)
    assert a['operator_sha256']!=b['operator_sha256'] and a==order_trace_receipt('a'*64,alpha=.1)
    with pytest.raises(ValueError): order_trace_receipt('not-a-digest')
