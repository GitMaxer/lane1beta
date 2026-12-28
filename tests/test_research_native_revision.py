from dataclasses import replace
from types import SimpleNamespace
import json, random
import numpy as np
import pytest
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.native_revision import NativeRevisionJournal,owner_sha256,append_native_revision


def fixture():
    owner=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=64,seed=179);h=owner.episodic
    q=(torch.arange(64)>=32).float();ec=torch.ones(1,32);dg=h.dg_code(ec,track_usage=False);h.ca3_store(q);h.ca3_store(q)
    return owner,q,ec,dg


def args(owner,j,q,ec,dg,i,**edits):
    return dict(expected_journal_sha256=j.sha256(),expected_owner_sha256=owner_sha256(owner),semantic_key=('subject','rel','scope'),
                version_id=f'v{i}',valid_from=i,valid_to=None,recorded_at=i+1,supersedes=f'v{i-1}' if i else None,
                ec=ec,dg=dg,ca3=q[None],context=torch.zeros(32),language_payload={'query':q,'target_ids':[17+i],'key':f'rec{i}','query_ca3_prediction':q},
                chronology=dict(source_sha256='abcde'[i]*64,trajectory_id='observation',step=0,tick=i,previous_tick=None)) | edits


def votes(owner,j,q,ec,dg,valid,known):
    rec=SimpleNamespace(**owner.verify(ec,dg=dg,ca3=q[None]))
    return owner.language_evidence(rec,q,[],research_version_route=j.route(('subject','rel','scope'),valid_at=valid,known_at=known))


def test_sequential_native_append_bitemporal_history_and_manifest():
    d,q,ec,dg=fixture();j=NativeRevisionJournal()
    for i in range(3):
        previous=j.sha256();j,r=append_native_revision(d,j,**args(d,j,q,ec,dg,i))
        assert r['journal_before_sha256']==previous and r['journal_after_sha256']==j.sha256()
        assert r['protected_residents']==i and r['native_episode_id']==i and r['ca3_weights_unchanged']
        assert set(votes(d,j,q,ec,dg,i,i+1)[0])=={17+i}
    assert set(votes(d,j,q,ec,dg,0,3)[0])=={17}
    assert set(votes(d,j,q,ec,dg,2,1)[0])=={17}
    assert set(votes(d,j,q,ec,dg,2,2)[0])=={18}
    assert not votes(d,j,q,ec,dg,2,0)[0]
    state=json.loads(json.dumps(j.state_dict()));assert NativeRevisionJournal.from_state_dict(state,expected_sha256=j.sha256())==j
    assert 'target_ids' not in str(state)
    with pytest.raises(ValueError):NativeRevisionJournal.from_state_dict(state,expected_sha256='0'*64)


@pytest.mark.parametrize('which',['replay','dht'])
def test_capacity_abstains_without_eviction(which):
    d,q,ec,dg=fixture();j=NativeRevisionJournal();j,_=append_native_revision(d,j,**args(d,j,q,ec,dg,0))
    if which=='replay':d.episodic.max_episodes=1
    else:d.episodic.vsa_dht.shard_capacity=1
    before=owner_sha256(d)
    with pytest.raises(ValueError,match='capacity'):append_native_revision(d,j,**args(d,j,q,ec,dg,1))
    assert owner_sha256(d)==before and set(votes(d,j,q,ec,dg,2,2)[0])=={17}


def test_stale_guard_duplicate_and_postwrite_rollback(monkeypatch):
    d,q,ec,dg=fixture();j=NativeRevisionJournal();j,_=append_native_revision(d,j,**args(d,j,q,ec,dg,0))
    before=owner_sha256(d);manifest=j.sha256();base=args(d,j,q,ec,dg,1)
    with pytest.raises(ValueError,match='stale'):append_native_revision(d,j,**(base|{'expected_owner_sha256':'0'*64}))
    dupe=base|{'language_payload':dict(base['language_payload'],key='rec0')}
    with pytest.raises(ValueError,match='duplicate'):append_native_revision(d,j,**dupe)
    assert owner_sha256(d)==before and j.sha256()==manifest
    original=d.store_episode; rng=torch.get_rng_state().clone();py=random.getstate();np_rng=np.random.get_state()
    def fail_after(*a,**kw):
        assert original(*a,**kw)
        d.episodic.episodes[0][5]['target_ids'][0]=99
        torch.rand(3);random.random();np.random.rand()
        raise RuntimeError('injected after native write')
    monkeypatch.setattr(d,'store_episode',fail_after)
    with pytest.raises(RuntimeError,match='injected after native write'):append_native_revision(d,j,**base)
    assert owner_sha256(d)==before and j.sha256()==manifest
    assert torch.equal(torch.get_rng_state(),rng) and random.getstate()==py and np.array_equal(np.random.get_state()[1],np_rng[1])
    assert set(d.episodic.vsa_dht.episodes_vsa)=={0} and d.episodic.episodes[0][5]['target_ids']==[17]


def test_conflicting_independent_revision_abstains():
    d,q,ec,dg=fixture();j=NativeRevisionJournal();j,_=append_native_revision(d,j,**args(d,j,q,ec,dg,0))
    j,_=append_native_revision(d,j,**args(d,j,q,ec,dg,1,supersedes=None))
    v,status=votes(d,j,q,ec,dg,1,2)
    assert not v and status=='research_version_contested'
