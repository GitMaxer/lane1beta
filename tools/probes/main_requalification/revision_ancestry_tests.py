import torch
from tools.probes.deep_research.revision_panel import run_seed


def test_native_revision_detached_ancestry():
    torch.set_num_threads(1)
    writes, reads = run_seed(401,2)
    assert len(writes)==7 and len(reads)==31
    assert all(r["ca3_weights_unchanged"] for r in writes)
    known=[r for r in reads if r["expected_id"] is not None]
    unknown=[r for r in reads if r["expected_id"] is None]
    assert all(r["route"]["selected_episode_id"]==r["expected_id"] for r in known)
    assert all(r["selected_support_tokens"]==(r["expected_token"],) for r in known)
    assert all(r["route"]["selected_episode_id"] is None and not r["selected_support_tokens"] for r in unknown)
    assert all(not r["execution_permitted"] and not r["release_permitted"] for r in reads)
    assert any(len(r["baseline_positive_ids"])>1 for r in known)


def _fixture():
    from types import SimpleNamespace
    from ziwago.config import HippocampusCfg
    from ziwago.memory.dual_hippocampus import DualHippocampus
    from tools.probes.deep_research.native_revision import (
        NativeRevisionJournal, owner_sha256, append_native_revision)
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=64,seed=479)
    h=d.episodic
    q=(torch.arange(64) >= 32).float()
    ec=torch.ones(1,32)
    dg=h.dg_code(ec,track_usage=False)
    h.ca3_store(q);h.ca3_store(q)
    j=NativeRevisionJournal()
    def args(j,i):
        return dict(expected_journal_sha256=j.sha256(),
                    expected_owner_sha256=owner_sha256(d),semantic_key=("s","r","world"),
                    version_id=f"v{i}",valid_from=i,valid_to=None,recorded_at=i+1,
                    supersedes="v0" if i else None,ec=ec,dg=dg,ca3=q[None],context=torch.zeros(32),
                    language_payload={"query":q,"target_ids":[17+i],"key":f"rec{i}"},
                    chronology=dict(source_sha256="ab"[i]*64,trajectory_id="measurement",
                                    step=0,tick=i,previous_tick=None))
    j,_=append_native_revision(d,j,**args(j,0))
    return d,j,q,ec,dg,args,SimpleNamespace


def test_v21_capacity_and_after_write_rollback(monkeypatch):
    import pytest
    from tools.probes.deep_research.native_revision import owner_sha256,append_native_revision
    d,j,q,ec,dg,args,_ = _fixture()
    cap=d.episodic.max_episodes
    d.episodic.max_episodes=1
    before=owner_sha256(d)
    with pytest.raises(ValueError,match="capacity"):
        append_native_revision(d,j,**args(j,1))
    assert owner_sha256(d)==before
    d.episodic.max_episodes=cap
    baseline=owner_sha256(d);manifest=j.sha256();a=args(j,1)
    original=d.store_episode
    def fail_after(*aa,**kw):
        assert original(*aa,**kw)
        d.episodic.episodes[0][5]["target_ids"][0]=99
        torch.rand(3)
        raise RuntimeError("after real append")
    monkeypatch.setattr(d,"store_episode",fail_after)
    rng=torch.get_rng_state().clone()
    with pytest.raises(RuntimeError,match="after real append"):
        append_native_revision(d,j,**a)
    assert owner_sha256(d)==baseline and j.sha256()==manifest
    assert torch.equal(torch.get_rng_state(),rng)
    assert d.episodic.episodes[0][5]["target_ids"]==[17]


def test_v21_unrecalled_version_cannot_use_native_previous_or_different_owner():
    from tools.probes.deep_research.native_revision import append_native_revision
    from tools.probes.deep_research.version_ancestry import observe_version_ancestry
    d,j,q,ec,dg,args,Namespace = _fixture()
    j,_=append_native_revision(d,j,**args(j,1))
    real=Namespace(**d.verify(ec,dg=dg,ca3=q[None]))
    info=observe_version_ancestry(d,j,real,q,[],semantic_key=("s","r","world"),valid_at=1,known_at=2)
    assert info["selected_support_tokens"]==(18,)
    # Explicit ablation of current owner from native observed receipt. Never
    # infer it from token support or stale previous tick.
    rec=Namespace(**vars(real))
    rec.recalled_episode_ids=[i for i in real.recalled_episode_ids if i!=1]
    rec.recall_scores=[s for i,s in zip(real.recalled_episode_ids,real.recall_scores) if i!=1]
    info=observe_version_ancestry(d,j,rec,q,[],semantic_key=("s","r","world"),valid_at=1,known_at=2)
    assert info["route"]["status"]=="selected_version_not_recalled"
    assert not info["selected_support_tokens"] and not info["selected_max_tokens"]
