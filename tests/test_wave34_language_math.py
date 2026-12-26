"""Wave34 CPU external training and scoring regressions."""
import math
import pytest
import torch

from ziwago.cognition.language.sll_bulk_objective import (
    exact_chunked_loss, score_full_vocab, fit_bulk_sll,
)
from ziwago.cognition.language.trace_role_geometry import raw_scaled_metrics


@pytest.mark.parametrize("chunk", [1, 2, 3, 10])
@pytest.mark.parametrize("soft", [False, True])
def test_centered_chunked_ce_common_offset_gradients(chunk, soft):
    x = torch.ones(1,1,requires_grad=True)
    w = torch.full((1,3),1e20,requires_grad=True)
    kwargs = dict(teacher_ids=torch.tensor([[0,2]]),teacher_probs=torch.tensor([[.25,.75]],dtype=torch.float64),teacher_weight=.4) if soft else {}
    target = torch.tensor([1])
    loss = exact_chunked_loss(x,w,target,chunk=chunk,**kwargs)
    loss.backward()
    expected = torch.full((1,3),1/3.)
    expected -= torch.tensor([[.1,.6,.3]] if soft else [[0.,1.,0.]])
    assert float(loss.detach()) == pytest.approx(math.log(3),abs=2e-7)
    torch.testing.assert_close(w.grad,expected,rtol=1e-6,atol=1e-7)
    # Opposite residuals are accumulated in FP32, not an exact nullspace proof.
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("dtype,offset",[(torch.float32,1e20),(torch.float64,1e200)])
def test_scores_large_offset_and_fp64_tie(dtype,offset):
    x=torch.ones(1,1,dtype=dtype)
    w=torch.full((1,3),offset,dtype=dtype)
    target=torch.tensor([1])
    score=score_full_vocab(x,w,target,chunk=2)
    metrics=raw_scaled_metrics(x,w,target,scale=3.,chunk=2)
    assert score["correct"]==metrics["correct"]==0
    assert score["mean_nll"]==pytest.approx(math.log(3))
    assert metrics["mean_nll"]==pytest.approx(math.log(3))
    assert metrics["mean_scaled_nll"]==pytest.approx(math.log(3))
    assert metrics["mean_rank_eventful"]==2
    if dtype==torch.float64:
        w=torch.tensor([[1.,1.+1e-12,0.]],dtype=dtype)
        assert score_full_vocab(x,w,target,chunk=2)["correct"]==1
        assert raw_scaled_metrics(x,w,target,chunk=2)["correct"]==1


def test_invalid_heldout_targets_not_silently_indexed():
    with pytest.raises(ValueError,match="Invalid heldout"):
        score_full_vocab(torch.ones(1,1),torch.ones(1,3),torch.tensor([-1]))
    with pytest.raises(ValueError,match="Invalid heldout"):
        score_full_vocab(torch.ones(1,1),torch.ones(1,3),torch.tensor([3]))


def test_nonfinite_ce_fails_closed():
    with pytest.raises(ValueError,match="Nonfinite"):
        exact_chunked_loss(torch.tensor([[1e20]]),torch.tensor([[1e20,1e20]]),torch.tensor([0]),chunk=1)
    with pytest.raises(ValueError,match="Nonfinite"):
        score_full_vocab(torch.tensor([[1e20]]),torch.tensor([[1e20,1e20]]),torch.tensor([0]),chunk=1)


def test_raw_nll_floor_handles_finite_large_vector_norm():
    x=torch.tensor([[1.,-1.]],dtype=torch.float64)
    w=torch.full((2,3),1e200,dtype=torch.float64)
    metrics=raw_scaled_metrics(x,w,torch.tensor([1]),chunk=2)
    assert metrics["mean_raw_nll_floor"]==pytest.approx(0.)
    assert metrics["mean_nll"]==pytest.approx(math.log(3))


@pytest.mark.parametrize("failure",["negative_id","heldout_signed_zero","heldout_mapping"])
def test_external_fit_rejects_invalid_heldout_or_changed_source(monkeypatch,failure):
    # Small external model stub to exercise complete fit control flow without
    # allocating the live 516x50,257 projector. Mapping uses real tensor indexing.
    from types import SimpleNamespace
    import ziwago.cognition.language.sll_bulk_objective as bulk
    class TinyModel:
        def __init__(self,loop,*args):
            self.base=loop.w_projector.clone()
            self.a=torch.nn.Parameter(torch.ones(1))
            self.b=torch.nn.Parameter(torch.ones(1))
            self.token_ids=list(loop.token_ids)
            self.id_to_col=torch.arange(3)
        def loss(self,*args,**kwargs):return self.a.square().sum()+self.b.square().sum()
        def candidate(self,**kwargs):return self.base.clone()
    monkeypatch.setattr(bulk,"NativeLowRankSLL",TinyModel)
    loop=SimpleNamespace(w_projector=torch.ones(516,3), token_ids=[0,1,2],token_to_col={0:0,1:1,2:2},
                         decoder_input=lambda x:x)
    valid=torch.ones((1,1),dtype=torch.bool)
    x=torch.ones((1,1),dtype=torch.long)
    loop.w_projector[0,0]=0.
    call_count=0
    def provide(inputs,mask):
        nonlocal call_count
        call_count+=1
        if call_count==2:
            if failure=="heldout_signed_zero":loop.w_projector[0,0]=-0.
            if failure=="heldout_mapping":loop.token_to_col={0:1,1:0,2:2}
        return torch.ones(*inputs.shape,516)
    expected=ValueError if failure=="negative_id" else RuntimeError
    with pytest.raises(expected,match="Invalid heldout native token target" if failure=="negative_id" else "Source projector or token mapping changed"):
        fit_bulk_sll(loop,[(x,x,valid)],[(x,-x if failure=="negative_id" else x,valid)],provide,
                     receiver_seed=1,receiver_state_fingerprint='a'*64,tokenizer_sha256='b'*64)
    assert call_count==2


def test_nuisance_nullspace_witness_uses_only_train_families():
    from tools.probes.role_nuisance_margin import role_nuisance_margin
    # e2 is equivalent-form nuisance, e1 is consistent semantic target.
    x=[[1,4],[1,8],[-1,-4],[-1,-8]]
    y=[1,1,-1,-1];f=['a','a','b','b']
    test=[[1,-8],[-1,8]]; labels=[1,-1];fam=['c','d']
    out=role_nuisance_margin(x,y,f,[(0,1),(2,3)],test,labels,fam,
                             required_margin=1.,equivalence_declared=True)
    assert out["numerical_nuisance_rank"]==1
    assert out["nullspace_dimension"]==1
    assert out["constrained_witness_metrics"]["train_nuisance_abs_max"]<1e-12
    assert out["constrained_witness_metrics"]["test_margin_pass"]==2
    # Altering heldout geometry cannot affect fitted witness.
    other=role_nuisance_margin(x,y,f,[(0,1),(2,3)],[[2,-3],[-2,3]],labels,fam,
                               required_margin=1.,equivalence_declared=True)
    assert out["constrained_witness"]==other["constrained_witness"]
    with pytest.raises(ValueError,match="family-disjoint"):
        role_nuisance_margin(x,y,f,[(0,1)],test,labels,['a','d'],equivalence_declared=True)
    with pytest.raises(ValueError,match="preserve"):
        role_nuisance_margin(x,y,f,[(0,2)],test,labels,fam,equivalence_declared=True)


def test_nuisance_can_exhaust_fixed_semantic_direction():
    from tools.probes.role_nuisance_margin import role_nuisance_margin
    out=role_nuisance_margin([[0,1],[0,2],[0,-1],[0,-2]],[1,1,-1,-1],
                             ['a','a','b','b'],[(0,1),(2,3)],
                             [[0,3],[0,-3]],[1,-1],['c','d'],
                             required_margin=1.,equivalence_declared=True)
    assert out["unrestricted_witness_metrics"]["train_margin_pass"]==4
    assert out["near_zero_projected_geometry"] is True
    assert out["constrained_witness_metrics"]["train_margin_pass"]==0
    assert out["release_permitted"] is False

def test_nll_floor_zero_product_not_nan():
    from ziwago.cognition.language.trace_role_geometry import native_nll_lower_bound
    assert native_nll_lower_bound(torch.tensor([1e308],dtype=torch.float64),3,0.).item()==pytest.approx(math.log(3))
