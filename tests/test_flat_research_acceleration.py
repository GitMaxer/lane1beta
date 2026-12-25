"""Research contracts: reduced graph algebra, context accounting, recomputation."""
from types import SimpleNamespace as NS
import torch

from ziwago.cortex.grouped_external_cortex import GroupedExternalCortex, compose_recurrent_operator
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.reduced_mesh_readout import ReducedMeshReadout
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.sll_corpus import prepare_sll_documents,DocumentWindows,ContextDocumentWindows,iter_document_batches
from ziwago.cortex.full_flat_trainer import _batch_masks,_external_features,causal_afferents,_trim_mask


def test_recurrent_composition_value_and_gradient():
    torch.manual_seed(31)
    z,g=4,16
    a=torch.randn(3,z,g,requires_grad=True)
    r=torch.randn(z,g,g,requires_grad=True)
    f=torch.randn(z,g,g,requires_grad=True)
    c=torch.randn(z*g,z*g)*.1
    fb=torch.nn.functional.linear(a.reshape(3,-1),c).reshape_as(a)
    expected=.5*torch.einsum("bzg,zng->bzn",a,r)+.25*torch.einsum("bzg,zng->bzn",fb,f)
    out=torch.nn.functional.linear(a.reshape(3,-1),compose_recurrent_operator(r,f,c)).reshape_as(a)
    torch.testing.assert_close(out,expected,rtol=2e-5,atol=5e-6)
    weight=torch.randn_like(a)
    g0=torch.autograd.grad((expected*weight).sum(),(a,r,f),retain_graph=True)
    g1=torch.autograd.grad((out*weight).sum(),(a,r,f))
    for k,j in zip(g0,g1):
        torch.testing.assert_close(k,j,rtol=3e-5,atol=5e-6)


def test_full_group_sequence_and_gradient_backend_agree():
    torch.manual_seed(8)
    cortex=SparselyGatedCorticalMoE(3,128,64,seed=8)
    a=GroupedExternalCortex(cortex,groups=16,recurrent_backend="factorized")
    b=GroupedExternalCortex(cortex,groups=16,recurrent_backend="composed")
    with torch.no_grad():
        for p in a.parameters():p.normal_(std=.03)
    b.load_state_dict(a.state_dict())
    x=torch.randn(2,12,64)
    ya,ra=a(x);yb,rb=b(x)
    torch.testing.assert_close(ra,rb,rtol=0,atol=0)
    torch.testing.assert_close(ya,yb,rtol=2e-5,atol=1e-6)
    probe=torch.randn_like(ya)
    (ya*probe).sum().backward();(yb*probe).sum().backward()
    for pa,pb in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(pa.grad,pb.grad,rtol=4e-5,atol=1e-7)
    for k,w in a.candidate_slow_weights().items():
        for name,value in w.items():assert torch.equal(value,b.candidate_slow_weights()[k][name])


class Codec:
    vocab_size=50257
    eos_token_id=50256
    sha256="d"*64
    @staticmethod
    def encode(text):return [int(x) for x in text.split()]


def test_document_context_no_crossing_and_each_target_once(tmp_path):
    path=tmp_path/"corpus"
    prepare_sll_documents(path,["1 2 3 4 5 6 7","20 21 22"],["90 91 92"],Codec(),
                          train_budget=100,heldout_budget=100)
    orig=DocumentWindows(path,"train",3)
    ctx=ContextDocumentWindows(path,"train",3,context_tokens=2)
    assert len(ctx)==len(orig)==4
    for i in range(len(ctx)):
        x,y,v,m=ctx[i]
        ox,oy,om=orig[i]
        assert torch.equal(x[m],ox[om]) and torch.equal(y[m],oy[om])
        assert bool((~m|v).all())
    x,y,v,m=ctx[1]
    assert x[v].tolist()==[2,3,4,5,6]
    assert m.tolist()==[False,False,True,True,True]
    x,_,v,m=ctx[3]
    assert x[v].tolist()==[20,21,22] and int(m.sum())==3
    assert sum(int(row[3].sum()) for row in ctx)==10
    batch=next(iter_document_batches(ctx,2,seed=1))
    xx,yy,vv,mm=_batch_masks(batch,torch.device("cpu"))
    assert int(_trim_mask(mm,2).sum())==2
    table=torch.randn(50257,64)
    # Prefix is causal input history, never a scored target.
    aff=causal_afferents(table,xx,vv)
    assert not aff[~vv].any()


def test_checkpoint_recurrence_preserves_values_and_gradients():
    torch.manual_seed(5)
    cortex=SparselyGatedCorticalMoE(2,128,64,seed=5)
    model=GroupedExternalCortex(cortex,groups=16,recurrent_backend="composed")
    loop=CoincidenceLanguageLoop(NS(n_in=64,n_columns=2,neurons_per_column=128))
    loop.ensure_tokens([0,1,2])
    head=ReducedMeshReadout(cortex.synaptic_mesh,loop,groups=16)
    u=torch.randn(2,8,64)
    a,e=_external_features(model,head,u,False)
    b,f=_external_features(model,head,u,True)
    assert torch.equal(a,b) and torch.equal(e,f)
    params=list(model.parameters())+list(head.parameters())[:-1]
    p=torch.randn_like(a)
    ga=torch.autograd.grad((a*p).sum(),params,allow_unused=True)
    gb=torch.autograd.grad((b*p).sum(),params,allow_unused=True)
    for x,y in zip(ga,gb):
        if x is None:assert y is None
        else:torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-8)


def test_balanced_zone_alignment_retains_silent_and_rare_active_classes():
    from ziwago.cortex.full_flat_trainer import balanced_zone_mse
    observed=torch.zeros(4,2,1)
    observed[0,0]=1.
    predicted=torch.zeros_like(observed,requires_grad=True)
    loss=balanced_zone_mse(predicted,observed)
    # Rare active error: 1/2 for zone0; silence-only zone1 error=0.
    assert float(loss.detach())==.25
    loss.backward()
    assert predicted.grad[0,0]<0
    assert not predicted.grad[1:].any()
