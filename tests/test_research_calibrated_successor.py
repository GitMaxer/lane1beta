from dataclasses import replace
import torch,pytest
from ziwago.research.successor_map import ObservedSuccessorMap
from ziwago.research.calibrated_successor import fit_calibrated_sparse


def base(x,y,i):
    return ObservedSuccessorMap("a"*64,0,1,((str(i),"lineage"),),((i,i+1),),x,y,torch.eye(x.shape[1]),torch.arange(x.shape[1]),torch.ones(x.shape[1]),True)

def test_reserve_vetoes_regime_shift_and_accepts_noisy_fit():
    g=torch.Generator().manual_seed(7);x=torch.randint(0,2,(40,8),generator=g).double()*2-1
    v=torch.randint(0,2,(20,8),generator=g).double()*2-1
    y=x*torch.roll(x,1,dims=1);y[0,0]*=-1;y[1,2]*=-1
    vy=v*torch.roll(v,1,dims=1)
    fit=base(x,y,0);res=base(v,vy,10)
    r=fit_calibrated_sparse(fit,res)
    assert r.candidate.sparse_valid.all()
    changed=replace(res,target_features=vy*torch.roll(v,2,dims=1))
    assert not fit_calibrated_sparse(fit,changed).candidate.sparse_valid.all()
    with pytest.raises(ValueError,match="distinct"):fit_calibrated_sparse(fit,fit)


def test_actual_native_reserve_cannot_be_heldout():
    from tools.probes.deep_research_v_successor_map import fixture
    from ziwago.research.successor_map import fit_successor_map
    from ziwago.research.calibrated_successor import propose_calibrated,verify_calibrated
    owner,journal,tr,lineages=fixture(913,"xor",train=30,test=1)
    fit=fit_successor_map(owner,journal,train_lineages=lineages[:20],valid_at=0,known_at=1)
    reserve=fit_successor_map(owner,journal,train_lineages=lineages[20:],valid_at=0,known_at=1)
    model=fit_calibrated_sparse(fit,reserve)
    t=tr[20];rec=owner.verify(t["ecs"][0],dg=t["dgs"][0],ca3=t["qs"][0][None])["recalled_episode_ids"]
    assert t["ids"][0] in rec
    with pytest.raises(ValueError,match="reserve lineage"):
        propose_calibrated(owner,journal,fit,reserve,model,expected_sha256=model.sha256(),source_key=t["keys"][0],source_recalled=rec)
    assert verify_calibrated(owner,journal,fit,reserve,model,proposal={},target_recalled=[],remaining_checks=0)["status"]=="budget_exhausted"
