import torch
from ziwago.research.algebraic_successor import sparse_monomials,gf2_affine
from tools.probes.deep_research_v_algebraic_successor import run


def test_gf2_exact_rank_and_underdetermined_abstention():
    g=torch.Generator().manual_seed(7)
    x=torch.randint(0,2,(30,8),generator=g).double()*2-1
    y=x*torch.roll(x,1,dims=1)*torch.roll(x,2,dims=1)
    w,rank,bad=gf2_affine(x,y)
    assert rank==9 and not bad
    z=torch.cat((x==1,torch.ones(30,1,dtype=torch.bool)),dim=1)
    assert torch.equal(2*((z.long()@w.long())%2).double()-1,y)
    w,rank,bad=gf2_affine(x[:4],y[:4]);assert rank<=4 and not w.numel()
    yy=y.clone();yy[-1,0]*=-1
    assert gf2_affine(x,yy)[2]


def test_sparse_parity_and_out_of_class():
    g=torch.Generator().manual_seed(19);x=torch.randint(0,2,(60,8),generator=g).double()*2-1
    y=x*torch.roll(x,1,dims=1)
    i,j,s,valid=sparse_monomials(x,y)
    assert valid.all() and torch.equal(x[:,i]*x[:,j]*s,y)
    y=x*torch.roll(x,1,dims=1)*torch.roll(x,2,dims=1)
    assert not sparse_monomials(x,y)[3].all()


def test_native_underfit_has_no_gf2_proposal():
    r=run(683,"xor",12,1)
    assert r["gf2_rank"]<=12
    assert not next(x for x in r["rows"] if x["arm"]=="gf2")["verified"]


def test_native_exact_sparse_requires_observed_target_and_pinned_proposal():
    import pytest
    from tools.probes.deep_research_v_successor_map import fixture
    from ziwago.research.successor_map import fit_successor_map
    from ziwago.research.algebraic_successor import fit_algebraic,propose_algebraic,verify_algebraic
    owner,journal,tr,train=fixture(703,"xor",train=40,test=1)
    base=fit_successor_map(owner,journal,train_lineages=train,valid_at=0,known_at=1)
    model=fit_algebraic(base)
    t=tr[-1];rec=owner.verify(t["ecs"][0],dg=t["dgs"][0],ca3=t["qs"][0][None])["recalled_episode_ids"]
    query=dict(expected_sha256=model.sha256(),source_key=t["keys"][0],source_recalled=rec,arm="sparse")
    p=propose_algebraic(owner,journal,base,model,**query)
    assert p["status"]=="feature_proposal"
    assert verify_algebraic(owner,journal,base,model,proposal=p,target_recalled=[],remaining_checks=1,**query)["selected_episode_id"] is None
    with pytest.raises(ValueError,match="altered"):
        verify_algebraic(owner,journal,base,model,proposal=p|{"feature":-p["feature"]},target_recalled=[],remaining_checks=1,**query)
    with pytest.raises(ValueError,match="stale"):
        propose_algebraic(owner,journal,base,model,**(query|{"expected_sha256":"0"*64}))
    actual=owner.verify(t["ecs"][1],dg=t["dgs"][1],ca3=t["qs"][1][None])["recalled_episode_ids"]
    assert verify_algebraic(owner,journal,base,model,proposal=p,target_recalled=actual,remaining_checks=1,**query)["selected_episode_id"]==t["ids"][1]
