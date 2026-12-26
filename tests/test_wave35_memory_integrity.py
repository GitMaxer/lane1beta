"""Actual memory entry-point regressions for phase preflight and receipt identity."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.event_address import _sites, reinstate


def _sha(x):
    return data_sha256(export_runtime_tree(x))


def _fixture():
    cfg=HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64,n_replay_batch=2)
    h=Hippocampus(cfg,seed=5);ec=torch.ones(1,32);dg=torch.zeros(1,96)
    a=torch.zeros(1,64);b=a.clone();a[0,0]=1;b[0,1]=1
    return h,ec,dg,a,b


@pytest.mark.parametrize('direction',['forward','reverse'])
def test_legacy_swr_pins_selected_episode_even_when_writer_reorders_and_mutates_bank(direction):
    h,ec,dg,a,b=_fixture();h.store_episode(ec,dg,a,.4,.1);h.store_episode(ec,dg,b,.6,.1)
    calls=[]
    def cb(_,error):
        calls.append(error)
        if len(calls)==1:
            h.episodes.reverse();h.episode_epochs.reverse();h.episodes[0][2].zero_()
    h.swr_replay(cb,direction=direction)
    assert calls==pytest.approx([.4,.6*.88] if direction=='forward' else [.6,.4*.88])
    assert h.w_ca3_seq[1,0].item()==pytest.approx(.03)


@pytest.mark.parametrize('gate_open',[False,True])
def test_combined_sleep_rejects_later_known_rem_failure_before_any_write(gate_open):
    h,ec,dg,a,b=_fixture();h.store_episode(ec,dg,a,.4,.1)
    h.store_episode(ec.repeat(2,1),dg.repeat(2,1),b.repeat(2,1),.6,.1)
    calls=[]; report={'previous':1};before=_sha(h)
    with pytest.raises(ValueError,match='REM populations'):
        h.sleep_cycle(lambda _,e:calls.append(e),adenosine=.8 if gate_open else .1,ach=.2,rem=True,
                      direction='forward',transition_report=report)
    assert calls==[] and _sha(h)==before and report=={'previous':1}


@pytest.mark.parametrize('combined',[False,True])
def test_swr_invalid_total_priority_keeps_legacy_epochs_and_receipt(combined):
    h,ec,dg,a,b=_fixture();h.episodes=[(ec,dg,a,3e38,.1),(ec,dg,b,3e38,.1)];h.episode_epochs=[0]
    before=_sha(h);report={'previous':1};calls=[]
    with pytest.raises(ValueError,match='total episode priority'):
        if combined:
            h.sleep_cycle(lambda _,e:calls.append(e),adenosine=.8,ach=.2,rem=False,transition_report=report)
        else:
            h.swr_replay(lambda _,e:calls.append(e),transition_report=report)
    assert _sha(h)==before and report=={'previous':1} and calls==[]


def _terminal_receipt():
    return {'event_id':'observed-A','window_offset':0,'event_position':1,'cue_sites':list(_sites('apple orange')),
            'target_position':1,'target_token_id':2,'prefix_ids':[1],'loss_status':'eventless','loss':None}


@pytest.mark.parametrize('fault',[{'target_position':0},{'target_token_id':999},{'prefix_ids':[3]},
                                  {'loss_status':'scored'},{'loss':.1},{'event_id':None},
                                  {'window_offset':-1},{'event_position':999},{'cue_sites':['',1]}])
def test_new_impossible_terminal_or_sensory_receipt_rejected_before_episode_storage(fault):
    h,ec,dg,a,_=_fixture();before=_sha(h)
    receipt=_terminal_receipt();receipt.update(fault)
    with pytest.raises(ValueError,match='learning_receipt'):
        h.store_episode(ec,dg,a,0,.1,language_payload={'query':torch.ones(64),'target_ids':[1,2],
                                                      'key':'bad','learning_receipt':receipt})
    assert _sha(h)==before


def test_receipt_owned_copy_preserves_real_sensory_onset_when_caller_edits_report():
    h,ec,dg,a,_=_fixture();receipt=_terminal_receipt();q=torch.arange(1,65,dtype=torch.float)
    h.store_episode(ec,dg,a,0,.1,language_payload={'query':q,'target_ids':[1,2],'key':'valid','learning_receipt':receipt})
    before=_sha(h);receipt['cue_sites'].append('abcdef');receipt['prefix_ids'].append(999)
    assert _sha(h)==before
    result,rep=reinstate(h.episodes,'apple orange',torch.ones(64),torch.ones(64))
    assert rep['event_id']=='observed-A' and rep['memory_share']==1.
    assert torch.allclose(result,torch.nn.functional.normalize(q,dim=0))


def test_native_dual_tick_returned_recall_lists_do_not_alias_owner():
    h,*_=_fixture();d=DualHippocampus(h.cfg,input_dim=32,seed=3)
    x=torch.randn(1,32,generator=torch.Generator().manual_seed(7));p=deepcopy(d)
    po=p.tick(x,ach=.8,adenosine=.1,learn=False,token_event=False)
    d.store_episode(po.hippo.ec,po.hippo.dg,po.hippo.ca3,.3,.1,context=p.episodic._context_ema)
    out=d.tick(x,ach=.8,adenosine=.1,learn=False,token_event=False)
    assert out.recalled_episode_ids==[0] and d._language_recall[1]==[0]
    before=_sha(d);out.recalled_episode_ids.append(999);out.recall_scores.clear()
    assert _sha(d)==before and d._language_recall[1]==[0]


def _voting_fixture():
    h,ec,dg,_,_=_fixture();d=DualHippocampus(h.cfg,input_dim=32,seed=3);q=torch.arange(64,dtype=torch.float)
    for target in (1,2):
        d.store_episode(ec,dg,q[None],.1,.1,language_payload={'query':q,'target_ids':[target],'key':str(target)})
    rec=SimpleNamespace(recalled_episode_ids=[0],recall_scores=[1.],predicted_next=q)
    return d,q,rec


def test_legacy_contested_or_dead_recalled_identity_cannot_vote():
    d,q,rec=_voting_fixture()
    assert set(d.language_evidence(rec,q,[])[0])=={1}
    d.episodic.episodes[1][5]['dht_episode_id']=0
    before=_sha(d);votes,_,diag=d.language_evidence(rec,q,[],return_diagnostics=True)
    assert not votes and _sha(d)==before
    assert [r['status'] for r in diag['episode_comparisons']]==['unresolved_dht_ownership']*2
    d.episodic.episodes.pop();d.episodic.vsa_dht._evict_episode(0)
    before=_sha(d);votes,_,diag=d.language_evidence(rec,q,[],return_diagnostics=True)
    assert not votes and _sha(d)==before
    assert diag['episode_comparisons'][0]['status']=='unresolved_dht_ownership'


def test_future_retained_recall_not_admitted_but_same_current_recall_unchanged():
    d,q,rec=_voting_fixture();rec.recalled_episode_ids=[];rec.recall_scores=[]
    d._language_recall=(d.tick_n+1,[0],[1.])
    assert d.language_evidence(rec,q,[])==({},'no_recall')
    d._language_recall=(d.tick_n,[0],[1.])
    assert d.language_evidence(rec,q,[])[1]=='supported_previous_tick'


@pytest.mark.parametrize('ids,scores',[([0],[]),([0,0],[1.,.5]),([True],[1.]),([0],[float('nan')])])
def test_invalid_recall_receipt_abstains(ids,scores):
    d,q,rec=_voting_fixture();rec.recalled_episode_ids=ids;rec.recall_scores=scores
    assert d.language_evidence(rec,q,[])==({},'invalid_recall_receipt')


@pytest.mark.parametrize('direction',['forward','reverse','auto'])
def test_exact_expected_swr_provenance_yield_readonly_matches_native_selected_windows(direction):
    from ziwago.memory.address_diagnostics import audit_swr_provenance_expectation
    h,ec,dg,a,b=_fixture()
    def c(traj,step,tick,prev):
        return {'source_sha256':'a'*64,'trajectory_id':traj,'step':step,'tick':tick,'previous_tick':prev}
    # Two attested trajectories interleaved by storage order. The current
    # contiguous window sampler cannot expose either true transition.
    records=[c('A',0,10,None),c('B',0,20,None),c('A',1,30,10),c('B',1,40,20)]
    for i,rec in enumerate(records):h.store_episode(ec,dg,a if i%2==0 else b,.4+i*.1,.1,chronology=rec)
    before=_sha(h);report=audit_swr_provenance_expectation(h,direction)
    assert _sha(h)==before
    assert report['observed_adjacent_pairs_in_bank']==2
    assert report['expected_eligible']==pytest.approx(1.) and report['expected_proven']==0.
    assert report['probability_any_proven']==0.
    assert sum(r['probability'] for r in report['windows'])==pytest.approx(1.)
    clone=deepcopy(h);trans={}
    selected=clone.swr_replay(direction=direction,transition_policy='provenance_only',transition_report=trans)
    actual=next(r for r in report['windows'] if r['episode_indices']==selected)
    assert trans['accepted']==actual['proven']==0 and _sha(h)==before
    # Organize the same stored rows only on an isolated fixture. No live
    # policy change. Some native windows now contain attested adjacency.
    h.episodes=[h.episodes[i] for i in [0,2,1,3]]
    before=_sha(h);alternative=audit_swr_provenance_expectation(h,direction)
    assert _sha(h)==before and 0.<alternative['expected_proven']<1.


def test_legacy_decimal_owner_claim_cannot_silently_disambiguate_integer_owner():
    d,q,rec=_voting_fixture();d.episodic.episodes[1][5]['dht_episode_id']='0'
    votes,_,diag=d.language_evidence(rec,q,[],return_diagnostics=True)
    assert not votes and len(diag['episode_comparisons'])==2
