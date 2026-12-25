from types import SimpleNamespace
import pytest
import torch
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cognition.language.external_readout_methods import fit_ridge,fit_adam


def make():
    g=torch.Generator().manual_seed(7)
    loop=SpikingLanguageLoop(SimpleNamespace(n_columns=2,neurons_per_column=128),seed=7)
    loop.ensure_tokens([12,90,3]); x=torch.randn(9,loop.d_features,generator=g)/10
    y=torch.tensor([12,90,3]*3); mask=torch.ones(9,dtype=torch.bool)
    return loop,x,y,mask


def test_dual_ridge_matches_direct_solve_and_source_immutable():
    loop,x,y,mask=make(); w0=loop.w_projector.clone(); r=.2
    result=fit_ridge(loop,x,y,mask,ridge=r,margin=1.,norm_corridor=None)
    yy=torch.nn.functional.one_hot(torch.tensor([loop.token_to_col[int(t)] for t in y]),3).double()-1/3
    xx=x.double(); out=w0.double()+torch.linalg.solve(xx.T@xx+len(x)*r*torch.eye(x.shape[1],dtype=torch.float64),xx.T@(yy-xx@w0.double()))
    torch.testing.assert_close(result.weights,out.float(),rtol=1e-5,atol=1e-7)
    assert result.report['solve']=='dual' and torch.equal(loop.w_projector,w0)


def test_primal_ridge_exact_small_projector_and_mask():
    loop=SimpleNamespace(w_projector=torch.tensor([[.2,.3],[.4,.1]]),d_features=2,
                          token_ids=[1,2],token_to_col={1:0,2:1},decoder_input=lambda x:x)
    x=torch.tensor([[1.,1.],[2.,-1.],[3.,1.],[0.,0.]])
    y=torch.tensor([1,2,1,-1]); mask=torch.tensor([True,True,True,False]); r=.3
    result=fit_ridge(loop,x,y,mask,ridge=r,norm_corridor=None)
    xx=x[mask].double(); target=torch.tensor([[.5,-.5],[-.5,.5],[.5,-.5]],dtype=torch.float64); base=loop.w_projector.double()
    expected=base+torch.linalg.solve(xx.T@xx+3*r*torch.eye(2,dtype=torch.float64),xx.T@(target-xx@base))
    torch.testing.assert_close(result.weights,expected.float()); assert result.report['solve']=='primal'
    assert result.report['masked_positions']==1


def test_adam_reduces_loss_norms_and_does_not_mutate_source():
    loop,x,y,mask=make(); w0=loop.w_projector.clone(); state=loop.generator.get_state().clone()
    yi=torch.tensor([loop.token_to_col[int(t)] for t in y])
    old=torch.nn.functional.cross_entropy(x@w0,yi)
    result=fit_adam(loop,x,y,mask,epochs=15,batch_size=9,learning_rate=.03,
                    anchor_strength=0.,distill=.1,norm_corridor=(1.,1.))
    assert torch.nn.functional.cross_entropy(x@result.weights,yi)<old
    torch.testing.assert_close(result.weights.norm(dim=0),torch.ones(3))
    assert torch.equal(loop.w_projector,w0) and torch.equal(loop.generator.get_state(),state)
    assert result.report['live_refinement_mode']=='chemistry_gain_only'


def test_method_budget_and_evidence_errors():
    loop,x,y,mask=make()
    with pytest.raises(ValueError,match='workspace'):fit_ridge(loop,x,y,mask,max_workspace_bytes=16)
    with pytest.raises(ValueError,match='workspace'):fit_adam(loop,x,y,mask,max_logits_bytes=16)
    with pytest.raises(ValueError,match='positions'):fit_ridge(loop,x,y,torch.zeros_like(mask))
