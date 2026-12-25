import torch
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.column_surrogate import ColumnSurrogate


def test_native_block_feedback_and_route_lanes():
    owner=SparselyGatedCorticalMoE(3,128,64,seed=17)
    model=ColumnSurrogate.from_cortex(owner)
    g=torch.Generator().manual_seed(7);s=torch.rand(2,3,128,generator=g)
    expected=torch.zeros_like(s)
    for (a,b),c in owner.inter_column_32x32.items():expected[:,b]+=c.forward(s[:,a])
    torch.testing.assert_close(model._feedback(s),expected,rtol=1e-5,atol=1e-6)
    x=torch.randn(2,3,64,generator=g); x=torch.nn.functional.normalize(x,dim=-1)
    activity,gates,diag=model(x,return_diagnostics=True)
    for i,c in enumerate(owner.columns):
        hint=(c.pyr.v_a-c.pyr.cfg.e_l)/20
        expected=c.w_ff.drive(x[:,0],apical_subspace_hint=hint)
        torch.testing.assert_close(diag[0]['ff_raw'][:,i],expected,rtol=1e-5,atol=2e-6)
    prior={i:model.initial_spikes[i:i+1] for i in range(3)}
    for t in range(3):
        _,native_gates=owner.route_top_k_columns(x[0,t:t+1],previous_col_spikes=prior)
        torch.testing.assert_close(gates[0,t],native_gates,rtol=1e-5,atol=1e-6)
        prior={i:activity[0,t,i:i+1].detach() for i in range(3)}
    assert activity.shape==(2,3,3,128) and gates.shape==(2,3,3)
    assert set(activity.detach().unique().tolist()) <= {0.,1.}
    assert (gates>0).sum(-1).eq(owner.top_k_active).all()
    alone,_=model(x[:1]);torch.testing.assert_close(alone,activity[:1],rtol=0,atol=0)


def test_native_weight_protection_and_gradients():
    owner=SparselyGatedCorticalMoE(2,128,64,seed=17)
    syn=owner.columns[0].w_ff; syn.pinned_block_mask=torch.zeros_like(syn.mask)
    syn.pinned_block_mask[syn.mask.nonzero()[0].unbind()]=True
    model=ColumnSurrogate.from_cortex(owner)
    gen=torch.Generator().manual_seed(8);x=torch.randn(2,4,64,generator=gen)
    y,_=model(x);(y[:,-1]*torch.randn(y[:,-1].shape,generator=gen)).sum().backward()
    for p in ('w_ff','w_fb','w_rec'):
        grad=getattr(model,p).grad;support=getattr(model,p+'_mutable'); assert torch.isfinite(grad).all();assert not grad[~support].any();assert grad[support].abs().sum()>0
    with torch.no_grad():model.w_ff.add_(10);model.w_rec.sub_(10); model.project_native_constraints_()
    candidates=model.candidate_slow_weights()
    for i,c in enumerate(owner.columns):
        for p,w in candidates[i].items():
            syn=getattr(c,p);lo,hi=syn._slow_weight_bounds();base=syn.w_slow
            assert torch.equal(w[~syn._mutable_weight_mask()],base[~syn._mutable_weight_mask()]); assert (w>=lo).all() and (w<=hi).all()
            assert ((w-base).norm(dim=-1)<=base.norm(dim=-1)*.1+1e-6).all()
