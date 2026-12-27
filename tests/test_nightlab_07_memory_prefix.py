"""Memory vote token identity must be exact at both observed prefix and storage."""
from types import SimpleNamespace
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.memory.hippocampus import valid_language_replay_payload
from ziwago.organism.trainer_handoff import data_sha256


def _sha(x):
    return data_sha256(export_runtime_tree(x))


def _fixture():
    torch.set_num_threads(1)
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),
                     input_dim=32,seed=9)
    h=d.episodic
    h.vsa_dht.next_ep_id=17
    ec=torch.randn(1,32,generator=torch.Generator().manual_seed(7))
    dg=h.dg_code(ec)
    ca3=torch.relu(dg @ h.w_dg_ca3.T)
    h.ca3_store(ca3);h.ca3_store(ca3)
    q=torch.arange(1,65,dtype=torch.float)
    assert d.store_episode(ec,dg,ca3,0,0,
       language_payload={'key':'train','query':q,'target_ids':[1,3]})
    rec=SimpleNamespace(**d.verify(ec))
    assert rec.recalled_episode_ids==[17]
    return d,q,ec,dg,ca3,rec


@pytest.mark.parametrize('bad',[1.9,1.,True,torch.tensor(True),torch.tensor([1]),'1',-1,2**31])
def test_pool_c_cannot_claim_exact_prefix_or_recover_invalid_identity(bad):
    d,q,_,_,_,rec=_fixture();before=_sha(d)
    votes,status,diag=d.language_evidence(rec,q,[bad],return_diagnostics=True)
    assert not votes and status=='invalid_prefix_identity'
    assert diag['positive_vote_count']==0 and diag['compared_episode_count']==0
    assert _sha(d)==before
    valid,status=d.language_evidence(rec,q,[1])
    assert status=='supported' and valid[3]>0


@pytest.mark.parametrize('bad',[torch.tensor(True),torch.tensor([1])])
def test_store_does_not_transmute_boolean_or_vector_into_token_id(bad):
    d,q,ec,dg,ca3,_=_fixture();before=_sha(d)
    payload={'key':'bad','query':q,'target_ids':[bad]}
    assert not valid_language_replay_payload(payload)
    with pytest.raises(ValueError,match='target_ids'):
        d.store_episode(ec,dg,ca3,.1,.1,language_payload=payload)
    assert _sha(d)==before


@pytest.mark.parametrize('bad',[torch.tensor(True),torch.tensor([1])])
def test_legacy_corrupt_payload_has_no_pool_c_vote_authority(bad):
    d,q,_,_,_,rec=_fixture();d.episodic.episodes[0][5]['target_ids']=[bad,3]
    before=_sha(d)
    votes,status,diag=d.language_evidence(rec,q,[],return_diagnostics=True)
    assert not votes and status=='no_matching_continuation'
    assert diag['episode_comparisons'][0]['status']=='invalid_language_payload'
    assert _sha(d)==before


def test_scalar_integer_legacy_target_and_vector_prefix_have_exact_discrete_votes():
    d,q,ec,dg,ca3,rec=_fixture()
    d.episodic.episodes[0][5]['target_ids']=[torch.tensor(1),torch.tensor(3),torch.tensor(3)]
    before=_sha(d)
    votes,status=d.language_evidence(rec,q,torch.tensor([1]))
    assert status=='supported' and set(votes)=={3}
    assert type(next(iter(votes))) is int
    assert _sha(d)==before
    assert d.store_episode(ec,dg,ca3,.1,.1,language_payload={
        'key':'scalar','query':q,'target_ids':[torch.tensor(2)]})
    assert d.episodic.episodes[-1][5]['target_ids']==[2]


def test_real_wrong_integer_prefix_keeps_intended_recovery_path():
    d,q,_,_,_,rec=_fixture();before=_sha(d)
    m,_,_=d.language_evidence(rec,q,[1],return_diagnostics=True)
    w,status,diag=d.language_evidence(rec,q,[2],return_diagnostics=True)
    assert status=='recovered_previous_prefix'
    assert 0<w[3]<m[3] and diag['prefix_mismatch_total']==1
    assert _sha(d)==before


def test_swr_never_supplies_categorical_mask_as_a_language_teaching_target():
    d,q,ec,dg,ca3,rec=_fixture();h=d.episodic
    h.episodes[0][5]['target_ids']=[torch.tensor(True)]
    assert d.store_episode(ec,dg,ca3,.1,.1,language_payload={
        'key':'genuine','query':q,'target_ids':[3]})
    writes=[];cortical=[]
    chosen=h.swr_replay(cortical_write=lambda _,e:cortical.append(e),direction='forward',
                        language_replay_write=lambda p,e:writes.append(p['key']))
    assert len(chosen)==len(cortical)==2
    assert writes==['genuine']
