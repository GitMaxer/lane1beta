import torch
import pytest
from ziwago.cognition.language.sll_bulk_objective import exact_chunked_loss
from ziwago.cognition.language.sll_corpus import prepare_sll_documents,DocumentWindows

@pytest.mark.parametrize('distill',[0.,.3])
def test_exact_chunked_matches_dense_gradients(distill):
    g=torch.Generator().manual_seed(7);n,d,v,r=5,9,23,3
    x=torch.randn(n,d,generator=g,requires_grad=True);w=torch.randn(d,v,generator=g,requires_grad=True)
    a=torch.randn(d,r,generator=g,requires_grad=True);b=torch.randn(r,v,generator=g,requires_grad=True)
    y=torch.tensor([0,5,11,22,9]);ids=torch.tensor([[1,0],[6,9],[17,11],[22,2],[9,0]]);p=torch.tensor([[.3,.7]]*n)
    result=exact_chunked_loss(x,w,y,a=a,b=b,chunk=4,teacher_ids=ids,teacher_probs=p,teacher_weight=distill)
    result.backward();grad=[z.grad.clone() for z in (x,w,a,b)]
    for z in (x,w,a,b):z.grad=None
    logits=x@(w+a@b);logp=logits.log_softmax(1);dense=-(1-distill)*logp[torch.arange(n),y].mean()-distill*(logp.gather(1,ids)*p).sum(1).mean();dense.backward()
    torch.testing.assert_close(result,dense,rtol=1e-5,atol=1e-5)
    for z,ref in zip((x,w,a,b),grad):torch.testing.assert_close(z.grad,ref,rtol=2e-5,atol=2e-5)


def test_fixed_document_windows_no_crossing_and_dedup(tmp_path):
    class Codec:
        vocab_size=50257;eos_token_id=50256;sha256='abc'
        def encode(self,text):return [ord(c) for c in text]
    m=prepare_sll_documents(tmp_path/'data',iter(['same doc','train one','train two']),iter(['same doc','heldout']),Codec(),train_budget=100,heldout_budget=100)
    assert m['train']['documents']==2 and m['train']['duplicates_excluded']==1
    ds=DocumentWindows(tmp_path/'data','train',4); x,y,valid=ds[2]
    assert y[valid][-1]==50256 and not valid[-1]
