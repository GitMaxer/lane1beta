"""Attested version filtering through actual native DHT recall and Mesh."""
from dataclasses import replace
from types import SimpleNamespace
import copy
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.memory import EpisodeVersion
from ziwago.research.versioned_routes import NativeVersionRoute,capture_native_version_binding
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def _sha(owner):
    return data_sha256(export_runtime_tree(owner))


def fixture(seed=5):
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=64,seed=seed)
    h=d.episodic
    q=(torch.arange(64)>=32).float()
    ec=torch.ones(1,32); dg=h.dg_code(ec,track_usage=False); ctx=torch.zeros(32)
    h.ca3_store(q);h.ca3_store(q)
    key=('subject','directed_relation','scope')
    rows=[];bindings=[]
    for i in range(2):
        sha='ab'[i]*64
        chronology=dict(source_sha256=sha,trajectory_id='observation',step=0,tick=i,previous_tick=None)
        assert d.store_episode(ec,dg,q[None],.1,.1,context=ctx,
            language_payload={'query':q,'target_ids':[17+i],'key':f'rec-{i}','query_ca3_prediction':q},
            chronology=chronology)
        eid=h.episodes[-1][5]['dht_episode_id']
        row=EpisodeVersion(key,f'v{i}',str(eid),sha,i,None,i+1,None if i==0 else 'v0')
        rows.append(row);bindings.append(capture_native_version_binding(h,row))
    recall=SimpleNamespace(**d.verify(ec,dg=dg,ca3=q[None]))
    route=NativeVersionRoute(tuple(rows),tuple(bindings),key,valid_at=2,known_at=2)
    return d,q,recall,route


@pytest.mark.parametrize('seed',range(5,10))
def test_exact_dht_collision_version_routes_existing_evidence_only(seed):
    d,q,recall,route=fixture(seed);h=d.episodic
    assert h.vsa_dht.episode_slot_codes[0]==h.vsa_dht.episode_slot_codes[1]
    assert set(recall.recalled_episode_ids)=={0,1}
    before=_sha(d);rng=torch.get_rng_state().clone()
    normal,_=d.language_evidence(recall,q,[])
    assert set(normal)=={17,18}
    current,_,diag=d.language_evidence(recall,q,[],return_diagnostics=True,research_version_route=route)
    assert current=={18:normal[18]}
    assert diag['research_version_route']['status']=='eligible_recalled_version'
    assert diag['recalled_episode_ids']==recall.recalled_episode_ids
    assert diag['research_version_route']['injected_episode_ids']==()
    for time_key,value in [('valid_at',0),('known_at',1)]:
        past=replace(route,**{time_key:value})
        old,_=d.language_evidence(recall,q,[],research_version_route=past)
        assert old=={17:normal[17]}
    assert _sha(d)==before and torch.equal(rng,torch.get_rng_state())


def test_no_recall_no_selected_id_no_fallback_to_stale_version():
    d,q,rec,route=fixture()
    old_only=SimpleNamespace(recalled_episode_ids=[0],recall_scores=[1.],predicted_next=rec.predicted_next)
    votes,status,diag=d.language_evidence(old_only,q,[],return_diagnostics=True,research_version_route=route)
    assert votes=={} and status=='research_version_selected_version_not_recalled'
    assert diag['research_version_route']['selected_episode_id'] is None
    no_recall=SimpleNamespace(recalled_episode_ids=[],recall_scores=[],predicted_next=rec.predicted_next)
    votes,status,diag=d.language_evidence(no_recall,q,[],return_diagnostics=True,research_version_route=route)
    assert votes=={} and status=='no_recall'
    assert diag['research_version_route']['status']=='native_no_recall'
    wrong_scope=replace(route,semantic_key=('subject','reversed_relation','scope'))
    assert d.language_evidence(rec,q,[],research_version_route=wrong_scope)==({},'research_version_unknown')


def test_conflicting_versions_abstain_without_selecting_any():
    d,q,rec,route=fixture()
    rows=(route.versions[0],replace(route.versions[1],supersedes=None))
    contested=replace(route,versions=rows)
    votes,status,diag=d.language_evidence(rec,q,[],return_diagnostics=True,research_version_route=contested)
    assert votes=={} and status=='research_version_contested'
    assert diag['research_version_route']['version_ids']==('v0','v1')


@pytest.mark.parametrize('tamper',['target','query','source','codes','owner_alias','evicted','chronology_duplicate'])
def test_tampering_exact_binding_fail_closed(tamper):
    d,q,rec,route=fixture();h=d.episodic
    ep=h.episodes[1]; payload=ep[5]
    if tamper=='target':payload['target_ids'][0]=19
    elif tamper=='query':payload['query'].add_(.01)
    elif tamper=='source':ep[6]['source_sha256']='c'*64
    elif tamper=='codes':h.vsa_dht.episode_slot_codes.pop(1)
    elif tamper=='owner_alias':
        alias=copy.deepcopy(h.episodes[0]);alias[5]['dht_episode_id']='01';h.episodes.append(alias)
    elif tamper=='evicted':h.vsa_dht._evict_episode(1)
    else:
        duplicate=copy.deepcopy(ep);duplicate[5]['dht_episode_id']=99;h.episodes.append(duplicate)
    before=_sha(d)
    votes,status,diag=d.language_evidence(rec,q,[],return_diagnostics=True,research_version_route=route)
    assert votes=={} and status in ('research_version_binding_unavailable','research_version_binding_changed')
    assert diag['research_version_route']['selected_episode_id'] is None
    assert _sha(d)==before


def test_binding_checks_scope_and_incomplete_address_receipts():
    d,q,rec,route=fixture();h=d.episodic
    with pytest.raises(ValueError):capture_native_version_binding(h,replace(route.versions[1],episode_id='01'))
    with pytest.raises(ValueError):capture_native_version_binding(h,replace(route.versions[1],source_id='c'*64))
    with pytest.raises(ValueError):replace(route,bindings=route.bindings[:1])
    with pytest.raises(ValueError):replace(route,bindings=(replace(route.bindings[0],native_episode_id=1),route.bindings[1]))
    with pytest.raises(ValueError):replace(route,valid_at=True)
    with pytest.raises(ValueError):d.language_evidence(rec,q,[],research_version_route={})
    h.episodes[1][5].pop('query_context')
    with pytest.raises(ValueError):capture_native_version_binding(h,route.versions[1])


def test_native_flat_premesh_route_read_only_full_vocab_and_retention():
    from test_v19_spiking_language import tiny_core
    d,q,rec,route=fixture();core=tiny_core()
    core.ba44_syntax_enabled=False;core.life.hippo=d;core.life._last_hippo=rec
    core.spiking_language_loop.mode='disabled'
    core._neuromod_reference=dict(core._raw_neuromod_gains())
    for i in (17,18):core.dendritic_plateau_readout._ensure_token_col(i)
    core.spiking_language_loop.ensure_tokens([17,18])
    before=core.spiking_language_loop.w_projector.clone()
    with pytest.raises(ValueError,match='read-only'):
        core._language_token_distribution(q,[],0,research_version_route=route)
    with core.evaluation_context():
        snap=core.export_runtime_state(reuse_tensors=True)
        for arm,expected in [(None,{17,18}),(route,{18}),(replace(route,known_at=1),{17})]:
            core.load_runtime_state(snap,remove_missing_attributes=True)
            ids,logits,_,_=core._language_token_distribution(q,[],0,
                **({'research_version_route':arm} if arm is not None else {}))
            ledger=core.last_chemistry_actuation['evidence_ledger']
            assert set(ledger['memory_context_tokens'])==expected
            assert ids==[17,18] and logits.numel()==2
            assert set(ledger['channels'])=={'mesh_decoder'}
            assert 'research_version_route' in ledger['context']['episodic_mesh_provenance'] if arm is not None else 'research_version_route' not in ledger['context']['episodic_mesh_provenance']
    assert torch.equal(before,core.spiking_language_loop.w_projector)


def test_data_only_route_manifest_roundtrip_and_external_digest_guard():
    import json
    d,q,rec,route=fixture()
    manifest=json.loads(json.dumps(route.state_dict()))
    restored=NativeVersionRoute.from_state_dict(manifest,expected_sha256=route.manifest_sha256())
    assert restored==route
    assert restored.report(d.episodic,rec.recalled_episode_ids)==route.report(d.episodic,rec.recalled_episode_ids)
    manifest['known_at']=1
    with pytest.raises(ValueError,match='digest'):
        NativeVersionRoute.from_state_dict(manifest,expected_sha256=route.manifest_sha256())
    assert 'target_ids' not in str(route.state_dict()) and 'query_ca3_prediction' not in str(route.state_dict())


def test_versioned_replay_rejects_stale_measurement_and_never_debits_owner():
    from ziwago.research.versioned_routes import ReplayUtilityReceipt,preview_versioned_replay
    d,q,rec,route=fixture();h=d.episodic
    old=ReplayUtilityReceipt(route.bindings[0],'family','m0','calibration',9.,2.,1)
    new=ReplayUtilityReceipt(route.bindings[1],'family','m1','calibration',1.,1.,2)
    before=_sha(h)
    result=preview_versioned_replay(h,[(route,rec.recalled_episode_ids,old),
                                      (route,rec.recalled_episode_ids,new)],budget_ticks=2)
    assert result['native_episode_ids']==(1,) and result['planned_ticks']==2
    assert result['rejected']==({'version_id':'v0','reason':'stale_or_wrong_utility_binding'},)
    assert not result['native_replay_performed'] and not result['native_debit_performed']
    assert _sha(h)==before
    assert preview_versioned_replay(h,[(route,[0],new)],budget_ticks=2)['native_episode_ids']==()
    with pytest.raises(ValueError):replace(new,split='heldout')
    with pytest.raises(ValueError):preview_versioned_replay(h,[(route,[0,1],new),(route,[0,1],new)],budget_ticks=4)
    with pytest.raises(ValueError):preview_versioned_replay(h,[(route,[0,1],new),(replace(route,known_at=1),[0,1],old)],budget_ticks=4)


def test_native_successor_refuses_graph_proximity_without_observed_adjacency():
    from ziwago.research.versioned_routes import preview_observed_successor
    import numpy as np
    d,q,rec,route=fixture()
    old=np.zeros(64)
    result=preview_observed_successor(d.episodic,route,route,rec.recalled_episode_ids,rec.recalled_episode_ids,
                                     old,old,alpha=.5,gamma=.9)
    assert result['status']=='unobserved_adjacency' and np.array_equal(result['state'],old)


def test_native_successor_accepts_unique_contiguous_observation_without_graph_write():
    import numpy as np
    from ziwago.research.versioned_routes import preview_observed_successor
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=64,seed=5);h=d.episodic
    q=(torch.arange(64)>=32).float();ec=torch.ones(1,32);dg=h.dg_code(ec,track_usage=False);ctx=torch.zeros(32)
    routes=[];source='e'*64
    for i in range(2):
        chronology=dict(source_sha256=source,trajectory_id='sequence',step=i,tick=i+4,previous_tick=None if i==0 else i+3)
        d.store_episode(ec,dg,q[None],.1,.1,context=ctx,language_payload={'query':q,'target_ids':[17+i],'key':f'v{i}'},chronology=chronology)
        version=EpisodeVersion((f'entity-{i}','relation','scope'),f'v{i}',str(i),source,0,None,1)
        binding=capture_native_version_binding(h,version)
        routes.append(NativeVersionRoute((version,),(binding,),version.semantic_key,1,1))
    before=_sha(h);old=np.zeros(64)
    result=preview_observed_successor(h,*routes,[0],[1],old,old,alpha=.5,gamma=.9)
    assert result['status']=='shadow_proposal' and result['source_native_episode_id']==0
    np.testing.assert_array_equal(result['state'],.5*h._binarize(q).numpy())
    assert not result['native_graph_write_performed'] and _sha(h)==before
    reversed_result=preview_observed_successor(h,*routes[::-1],[1],[0],old,old,alpha=.5,gamma=.9)
    assert reversed_result['status']=='unobserved_adjacency'
    absent=preview_observed_successor(h,*routes,[0],[],old,old,alpha=.5,gamma=.9)
    assert absent['status']=='version_route_unavailable'


def test_versioned_native_probe_is_not_answer_lookup():
    from tools.probes.deep_research_v_versioned_native import run
    report=run(seeds=(42,),families=2)
    assert len(report['rows'])==10 and not report['release_permitted']
    assert all(r['gated_other_owner_count']==0 for r in report['rows'])
    assert all(r['gated_expected_vote']==r['expected_version_available'] for r in report['rows'])


def test_real_vote_owners_and_shared_tdr_context_origin():
    from test_v19_spiking_language import tiny_core
    d,q,rec,route=fixture();core=tiny_core()
    core.ba44_syntax_enabled=False;core.life.hippo=d;core.life._last_hippo=rec
    core._neuromod_reference=dict(core._raw_neuromod_gains())
    core.spiking_language_loop.mode='disabled'
    for i in (17,18):core.dendritic_plateau_readout._ensure_token_col(i)
    core.spiking_language_loop.ensure_tokens([17,18])
    normal,_=d.language_evidence(rec,q,[])
    observed,_,diag=d.language_evidence(rec,q,[],return_diagnostics=True,capture_vote_ancestry=True)
    assert observed==normal and diag['vote_owner_episode_ids']=={17:[0],18:[1]}
    with core.evaluation_context():
        snap=core.export_runtime_state(reuse_tensors=True)
        branches=[]
        for ablation in ({},{'tdr_pool_c':True}):
            core.load_runtime_state(snap,remove_missing_attributes=True)
            ids,logits,_,_=core._language_token_distribution(q,[],0,
                research_version_route=route,research_trace_ancestry=True,ablation=ablation)
            branches.append((ids,logits.clone(),dict(core._last_mesh_context)))
        first=branches[0][2]['research_source_ancestry'];second=branches[1][2]['research_source_ancestry']
        assert first['episodic_owner_ids']==[1] and first['tdr_pool_c_owner_ids']==[1]
        assert first['shared_owner_ids']==[1] and not first['complete'] and not first['gate_applied']
        assert second['episodic_owner_ids']==[1] and second['tdr_pool_c_owner_ids']==[]
        assert second['shared_owner_ids']==[]
        from ziwago.research.native import observed_ancestry
        observed=observed_ancestry(branches[0][2])
        assert observed['sources']['tdr']['episode_ids']==(1,)
        assert observed['shared_owner_ids']==(1,) and not observed['complete']
        assert branches[0][0]==branches[1][0]==[17,18]


def test_max_vote_ancestry_does_not_count_weaker_or_duplicate_source():
    d,q,rec,route=fixture();h=d.episodic
    h.episodes[1][5]['target_ids'][0]=17
    rec=SimpleNamespace(recalled_episode_ids=[0,1],recall_scores=[1.,.5],predicted_next=rec.predicted_next)
    votes,_,diag=d.language_evidence(rec,q,[],return_diagnostics=True,capture_vote_ancestry=True)
    assert set(votes)=={17} and diag['vote_owner_episode_ids']=={17:[0]}
    rec.recall_scores=[1.,1.]
    votes,_,diag=d.language_evidence(rec,q,[],return_diagnostics=True,capture_vote_ancestry=True)
    assert diag['vote_owner_episode_ids']=={17:[0,1]}


def test_observation_only_ancestry_preserves_native_score_and_event_count():
    from test_v19_spiking_language import tiny_core
    d,q,rec,route=fixture();core=tiny_core()
    core.ba44_syntax_enabled=False;core.life.hippo=d;core.life._last_hippo=rec
    core._neuromod_reference=dict(core._raw_neuromod_gains())
    for i in (17,18):core.dendritic_plateau_readout._ensure_token_col(i)
    core.spiking_language_loop.ensure_tokens([17,18])
    with pytest.raises(ValueError,match='read-only'):
        core._language_token_distribution(q,[],0,research_trace_ancestry=True)
    branches=[]
    with core.evaluation_context():
        snap=core.export_runtime_state(reuse_tensors=True)
        for trace in (False,True):
            core.load_runtime_state(snap,remove_missing_attributes=True)
            ids,logits,out,l5=core._language_token_distribution(q,[],0,research_version_route=route,
                **({'research_trace_ancestry':True} if trace else {}))
            branches.append((ids,logits.clone(),out.spike_count_window.clone(),l5.clone()))
    assert branches[0][0]==branches[1][0]
    assert all(torch.equal(a,b) for a,b in zip(branches[0][1:],branches[1][1:]))
