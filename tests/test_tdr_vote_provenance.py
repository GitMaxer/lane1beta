"""Opt-in support receipts are diagnostic, not new token or memory authority."""
from types import SimpleNamespace
import pytest
import torch

from ziwago.cognition.language.tdr import TokenCandidateIndex
from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256


class TinyEncoder:
    def encode_token_id(self, token_id):
        v=torch.zeros(16);v[token_id%16]=1;return v

    def project_token_to_cortex(self, token_id):
        v=torch.zeros(4);v[token_id%4]=1;return v


def digest(owner):
    if isinstance(owner,TokenCandidateIndex):
        return data_sha256({k:v for k,v in vars(owner).items() if k!='encoder'})
    return data_sha256(export_runtime_tree(owner))


@pytest.mark.parametrize('budget,reserved,target,gain,expected',[
    (None,(),None,2.,{5:2.,2:1.,7:2./3}),
    (None,(5,),None,2.,{2:1.,7:2./3}),
    (1,(),None,2.,{5:2.}),
    (1,(5,),None,2.,{}),
    (1,(),3,2.,{}),  # forced target replaces ordinary C winner
    (0,(),None,2.,{}),
    (None,(),None,0.,{}),
    (None,(),None,-1.,{}),
    (None,(),None,10.,{5:4.,2:2.,7:4./3}),
])
def test_pool_c_rank_receipt_exact_selection_and_default_schema(budget,reserved,target,gain,expected):
    idx=TokenCandidateIndex(TinyEncoder());tokens=list(range(8))
    idx.ensure_vocab(tokens);before=digest(idx)
    kw=dict(budget=budget,reserved_tokens=reserved,target_token=target,pool_a=0,pool_b=0,
            pool_c_scores={5:4.,2:3.,7:2.,3:-1.,99:100.},pool_c_prior=gain)
    plain=idx.propose(torch.zeros(4),[],tokens,**kw)
    got=idx.propose(torch.zeros(4),[],tokens,**kw,capture_pool_provenance=True)
    assert got.cols==plain.cols and got.tokens==plain.tokens
    assert got.report.pop('pool_c_rank_contributions')==expected
    assert got.report==plain.report and 'pool_c_rank_contributions' not in plain.report
    assert digest(idx)==before
    assert set(expected)<=set(got.report['context_scores'])


@pytest.mark.parametrize('tokens',[[],[0,1]])
def test_empty_or_no_query_still_has_explicit_empty_provenance(tokens):
    idx=TokenCandidateIndex(TinyEncoder())
    plain=idx.propose(torch.zeros(4),[],tokens)
    got=idx.propose(torch.zeros(4),[],tokens,capture_pool_provenance=True)
    assert got.report.pop('pool_c_rank_contributions')=={}
    assert got.report==plain.report and got.cols==plain.cols


def test_overlapping_a_b_c_reports_original_c_rank_not_total_context_score():
    idx=TokenCandidateIndex(TinyEncoder())
    proposal=idx.propose(torch.tensor([0.,1.,0.,0.]),[5],list(range(8)),pool_c_scores={5:9.,1:5.},
        pool_a=8,pool_b=8,capture_pool_provenance=True)
    receipt=proposal.report['pool_c_rank_contributions'];context=proposal.report['context_scores']
    assert receipt=={5:1.,1:.5}
    assert context[5]>receipt[5] and context[1]>receipt[1]


def test_legacy_int_convertible_duplicate_keys_report_actual_summed_rank_support():
    idx=TokenCandidateIndex(TinyEncoder())
    kw=dict(pool_a=0,pool_b=0,pool_c_scores={5:4.,'5':3.,2:2.},pool_c_prior=2.)
    plain=idx.propose(torch.zeros(4),[],list(range(8)),**kw)
    got=idx.propose(torch.zeros(4),[],list(range(8)),**kw,capture_pool_provenance=True)
    assert got.report.pop('pool_c_rank_contributions')=={5:3.,2:2./3}
    assert got.report==plain.report and got.cols==plain.cols and got.tokens==plain.tokens


def test_pool_capture_requires_strict_bool_before_vocab_mutation():
    idx=TokenCandidateIndex(TinyEncoder());before=digest(idx)
    with pytest.raises(ValueError,match='capture_pool_provenance'):
        idx.propose(torch.ones(4),[1],[1,2],capture_pool_provenance=1)
    assert digest(idx)==before


@pytest.fixture
def memory():
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5)
    d.episodic.vsa_dht.next_ep_id=17
    q=torch.arange(1,65,dtype=torch.float)
    ec=torch.ones(1,32);dg=torch.zeros(1,96)
    for i,targets in enumerate(([7,3,7],[7,4],[7,3,5])):
        assert d.store_episode(ec,dg,q[None],.1,.1,language_payload={'query':q,'target_ids':targets,'key':str(i)})
    rec=SimpleNamespace(recalled_episode_ids=[17,18,19],recall_scores=[.6,1.,1.],predicted_next=q)
    return d,q,rec


def captured(d,q,rec,prefix=()):
    before=digest(d)
    old=d.language_evidence(rec,q,prefix,return_diagnostics=True)
    got=d.language_evidence(rec,q,prefix,return_diagnostics=True,capture_vote_ancestry=True)
    assert got[:2]==old[:2] and got[:2]==d.language_evidence(rec,q,prefix)
    contributors=got[2].pop('vote_owner_episode_ids')
    winners=got[2].pop('vote_winning_episode_ids')
    assert got[2]==old[2] and digest(d)==before
    assert set(contributors)==set(winners)=={t for t,v in got[0].items() if v>0}
    assert all(set(winners[t])<=set(contributors[t]) for t in winners)
    return contributors,winners


def test_vote_ancestry_distinguishes_all_positive_contributors_and_actual_max_ties(memory):
    d,q,rec=memory
    contributors,winners=captured(d,q,rec)
    assert contributors=={7:[17,18,19],3:[17,19],4:[18],5:[19]}
    assert winners=={7:[18,19],3:[19],4:[18],5:[19]}
    # Return values are caller-owned, not aliases into episodic state.
    contributors[7].clear();winners[7].append(99)
    assert captured(d,q,rec)[1][7]==[18,19]


def test_prefix_recovery_and_nonpositive_or_contested_owner_never_get_false_authority(memory):
    d,q,rec=memory
    contributors,winners=captured(d,q,rec,[7])
    assert contributors[3]==[17,19] and winners[3]==[19]
    rec.recall_scores=[0.,1.,1.]
    assert 17 not in captured(d,q,rec)[0][7]
    d.episodic.episodes[0][5]['dht_episode_id']=18  # contested owner
    contributors,winners=captured(d,q,rec)
    assert contributors=={7:[19],3:[19],5:[19]} and contributors==winners


def test_invalid_recall_prefix_and_no_recall_capture_empty_receipts(memory):
    d,q,rec=memory
    assert captured(d,q,None)==({}, {})
    assert captured(d,q,rec,[True])==({}, {})
    rec.recalled_episode_ids=[17,17,19]
    assert captured(d,q,rec)==({}, {})


def test_previous_tick_receipt_keeps_native_dht_identity_and_stale_owner_is_empty(memory):
    d,q,rec=memory
    d._language_recall=(d.tick_n,list(rec.recalled_episode_ids),list(rec.recall_scores))
    rec.recalled_episode_ids=[];rec.recall_scores=[]
    assert d.language_evidence(rec,q,[])[1]=='supported_previous_tick'
    assert captured(d,q,rec)[1][7]==[18,19]
    d._language_recall=(d.tick_n+1,[17],[1.])
    assert captured(d,q,rec)==({}, {})


def test_vote_capture_requires_diagnostics_and_strict_bool(memory):
    d,q,rec=memory;before=digest(d)
    for kw in ({'capture_vote_ancestry':True},{'capture_vote_ancestry':1,'return_diagnostics':True}):
        with pytest.raises(ValueError,match='capture_vote_ancestry'):
            d.language_evidence(rec,q,[],**kw)
    assert digest(d)==before


def test_vote_ancestry_from_actual_native_verify_nonpositional_id():
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=9)
    h=d.episodic;h.vsa_dht.next_ep_id=29
    ec=torch.randn(1,32,generator=torch.Generator().manual_seed(7));dg=h.dg_code(ec)
    ca3=torch.relu(dg@h.w_dg_ca3.T);h.ca3_store(ca3);h.ca3_store(ca3)
    q=torch.arange(1,65,dtype=torch.float)
    assert d.store_episode(ec,dg,ca3,0,0,language_payload={'query':q,'target_ids':[1,3],'key':'actual'})
    rec=SimpleNamespace(**d.verify(ec));assert rec.recalled_episode_ids==[29]
    contributors,winners=captured(d,q,rec)
    assert contributors==winners=={1:[29],3:[29]}
