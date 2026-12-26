"""Waking numerical admission, REM callback identity, offline chronology candidate."""
from copy import deepcopy

import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.address_diagnostics import audit_chronological_replay_candidate
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256


def _sha(x):
    return data_sha256(export_runtime_tree(x))


def _fixture():
    cfg=HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64,n_replay_batch=2)
    h=Hippocampus(cfg,seed=5);ec=torch.ones(1,32);dg=torch.zeros(1,96)
    a=torch.zeros(1,64);b=a.clone();a[0,0]=1;b[0,1]=1
    return h,ec,dg,a,b


@pytest.mark.parametrize('bad',[torch.full((1,32),float('nan')),torch.full((1,32),float('inf')),torch.ones(1,1,32),torch.empty(0,32)])
@pytest.mark.parametrize('dual',[False,True])
def test_invalid_waking_input_cannot_change_clocks_or_learning_state(bad,dual):
    h,*_=_fixture();owner=DualHippocampus(h.cfg,input_dim=32,seed=5) if dual else h
    before=_sha(owner)
    with pytest.raises(ValueError):
        (owner.tick if dual else owner.step)(bad,ach=.8,adenosine=.1,learn=True)
    assert _sha(owner)==before


def test_wrong_direct_width_or_dtype_fails_before_tick_advance():
    h,*_=_fixture();before=_sha(h)
    for bad in (torch.ones(1,31),torch.ones(1,32,dtype=torch.float64)):
        with pytest.raises(ValueError):h.step(bad,ach=.8,adenosine=.1)
        assert _sha(h)==before


def test_one_sample_direct_ec_vector_matches_canonical_batch_exactly():
    a,*_=_fixture();b=deepcopy(a);x=torch.arange(1,33,dtype=torch.float)
    assert _sha(a.step(x,ach=.8,adenosine=.1,learn=False))==_sha(b.step(x[None],ach=.8,adenosine=.1,learn=False))
    assert _sha(a)==_sha(b)


def test_finite_large_ec_amplitude_does_not_collapse_to_grid_phase_under_rms_overflow():
    h,*_=_fixture();x=torch.arange(1,33,dtype=torch.float).unsqueeze(0)
    assert torch.allclose(h.encode_ec(x),h.encode_ec(x*1e20),atol=2e-6,rtol=2e-6)
    # Normal rows of a mixed batch retain the exact ordinary computation.
    mix=torch.cat((x,x*1e20));out=h.encode_ec(mix)
    rms=mix[:1].pow(2).mean(-1,keepdim=True).sqrt().clamp(min=1e-6)
    baseline=torch.cos(h.grid_freq*((mix[:1]/rms)@h.w_in_ec.t())+h.grid_phase)
    assert torch.allclose(out[:1],baseline,atol=2e-6,rtol=2e-6)
    assert torch.allclose(out[1:],baseline,atol=2e-6,rtol=2e-6)


@pytest.mark.parametrize('bad',[torch.full((1,64),float('nan')),torch.ones(1,63),torch.ones(1,64,dtype=torch.float64)])
def test_invalid_ca3_cue_does_not_return_false_zero_or_write_metrics(bad):
    h,*_=_fixture();h.ca3_retrieve(torch.ones(1,64));before=_sha(h)
    with pytest.raises(ValueError):h.ca3_retrieve(bad)
    with pytest.raises(ValueError):h.ca3_predict_next(bad)
    assert _sha(h)==before


@pytest.mark.parametrize('arg',['novelty_level','cortisol','bdnf'])
def test_invalid_neurogenesis_modulators_fail_before_rng_or_cell_mutation(arg):
    h,*_=_fixture();before=_sha(h)
    with pytest.raises(ValueError):h.neurogenesis(**{arg:float('nan')})
    assert _sha(h)==before


def _rem_fixture():
    h,ec,dg,a,b=_fixture()
    for i,ca3 in enumerate((a,b)):
        h.store_episode(ec*(i+1),dg,ca3,.4+.2*i,.1,
                        language_payload={'query':torch.ones(64),'target_ids':[i],'key':str(i),
                                          'cortical_traces':{0:torch.arange(4,dtype=torch.float)}})
    h.episode_epochs[0]=1
    return h


@pytest.mark.parametrize('mutation',['evict','reorder','ca3','trace'])
def test_rem_callbacks_use_pinned_sources_and_never_report_stale_trace_indices(mutation):
    h=_rem_fixture();ref=deepcopy(h);rcalls=[];ref.rem_recombine(lambda _,e:rcalls.append(e));calls=[]
    def cb(_,error):
        calls.append(error)
        if len(calls)!=1:return
        if mutation=='evict':h.episodes.pop(0);h.episode_epochs.pop(0)
        elif mutation=='reorder':h.episodes.reverse();h.episode_epochs.reverse()
        elif mutation=='ca3':h.episodes[0][2].zero_()
        else:h.episodes[0][5]['cortical_traces'][0].zero_()
    report=h.rem_recombine(cb)
    assert calls==pytest.approx(rcalls) and len(calls)==2
    for name in ('w_ca3_seq','w_semantic_graph','w_semantic_graph_consolidated','concept_salience','concept_salience_floor'):
        assert torch.equal(getattr(h,name),getattr(ref,name))
    assert report['interleaved_pairs']==1
    if mutation=='reorder':
        assert report['interleaved_episode_pairs']==[{'fresh_episode_index':0,'old_episode_index':1}]
        assert 'interleaved_pairs_unresolved' not in report
    else:
        assert report['interleaved_episode_pairs']==[] and report['interleaved_pairs_unresolved']==1


def _chronological_fixture():
    h,ec,dg,a,b=_fixture()
    def c(tr,step,tick,prev):return {'source_sha256':'a'*64,'trajectory_id':tr,'step':step,'tick':tick,'previous_tick':prev}
    for i,r in enumerate((c('A',0,10,None),c('B',0,20,None),c('A',1,30,10),c('B',1,40,20))):
        h.store_episode(ec,dg,a if i%2==0 else b,.4+i*.1,.1,chronology=r)
    return h


@pytest.mark.parametrize('direction',['forward','reverse','auto'])
def test_offline_candidate_uses_only_attested_chain_and_eliminates_storage_order_nuisance(direction):
    h=_chronological_fixture();before=_sha(h);report=audit_chronological_replay_candidate(h,direction)
    assert _sha(h)==before
    assert report['attested_bank_pairs']==2 and report['native']['expected_proven']==0
    assert report['candidate']['expected_proven']==pytest.approx(1.)
    assert report['candidate']['expected_events']==pytest.approx(2.)
    assert report['candidate']['abstract_cost_per_proven']==pytest.approx(3.)
    assert report['native']['abstract_cost_per_proven'] is None
    alt=deepcopy(h);alt.episodes=[alt.episodes[i] for i in [3,0,2,1]];before=_sha(alt)
    reordered=audit_chronological_replay_candidate(alt,direction)
    assert _sha(alt)==before
    def identities(r):
        return sorted((row['seed_chronology']['tick'],[c['tick'] for c in row['candidate_chronologies']],row['candidate_direction']) for row in r['windows'])
    assert identities(report)==identities(reordered)
    assert report['candidate']['expected_proven']==pytest.approx(reordered['candidate']['expected_proven'])


def test_missing_or_duplicate_provenance_mass_stays_singleton_without_invented_bridge():
    h=_chronological_fixture();h.episodes[2][6].update(h.episodes[0][6]);h.episodes[3][6].update({'previous_tick':999})
    before=_sha(h);r=audit_chronological_replay_candidate(h,'forward')
    assert _sha(h)==before and r['attested_bank_pairs']==0
    assert r['candidate']['expected_events']==pytest.approx(1.)
    assert r['candidate']['expected_proven']==0 and r['candidate']['probability_any_proven']==0
    assert all(len(row['candidate_episode_indices'])==1 for row in r['windows'])
