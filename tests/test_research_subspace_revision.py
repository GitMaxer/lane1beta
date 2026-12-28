import torch,pytest
from types import SimpleNamespace
from ziwago.research.native_continual import TrainingCapture,feature_coordinates
from ziwago.research.subspace_revision import SubspaceRevision
from ziwago.research.subspace_projector import SubspaceProjector
def fixture():
    loop=SimpleNamespace(architecture_id="x",d_features=4,token_ids=[0,1,2],w_projector=torch.zeros(4,3))
    def cap(i,x,y):
        return TrainingCapture(str(i),str(i),"old_train",f"{i:064x}",tuple(loop.token_ids),feature_coordinates(loop),torch.tensor([x],dtype=torch.float32),torch.tensor([y],dtype=torch.long),1,1,0)
    return loop,cap
def test_exact_retract_and_compaction_with_actual_original_receipt():
    l,c=fixture();a=c(1,[1,0,0,0],0);b=c(2,[0,1,0,0],1);r=SubspaceRevision(l)
    r.advance(l,[a,b],expected_sha256=r.sha256())
    w,comp=r.advance(l,[],retract=[a],expected_sha256=r.sha256(),compact=True)
    s=SubspaceProjector(4,l.token_ids);ref=s.advance(l,[b])
    assert comp["rank_before"]==2 and comp["rank_after"]==1 and torch.equal(w,ref)
def test_wrong_or_reused_receipt_preserves_state():
    l,c=fixture();a=c(1,[1,0,0,0],0);b=c(2,[0,1,0,0],1);r=SubspaceRevision(l)
    r.advance(l,[a,b],expected_sha256=r.sha256());before=r.sha256()
    with pytest.raises(ValueError):r.advance(l,[],retract=[c(1,[1,0,0,0],2)],expected_sha256=before)
    assert r.sha256()==before
    with pytest.raises(ValueError):r.advance(l,[a],expected_sha256=before)
    assert r.sha256()==before
