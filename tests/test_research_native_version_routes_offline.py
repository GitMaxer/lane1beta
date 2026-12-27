"""Attested version filtering through actual native DHT recall and Mesh."""
from dataclasses import replace
from types import SimpleNamespace
import copy
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from tools.probes.deep_research.memory import EpisodeVersion
from tools.probes.deep_research.versioned_routes import NativeVersionRoute,capture_native_version_binding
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
    from tools.probes.deep_research.versioned_routes import ReplayUtilityReceipt,preview_versioned_replay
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
    from tools.probes.deep_research.versioned_routes import preview_observed_successor
    import numpy as np
    d,q,rec,route=fixture()
    old=np.zeros(64)
    result=preview_observed_successor(d.episodic,route,route,rec.recalled_episode_ids,rec.recalled_episode_ids,
                                     old,old,alpha=.5,gamma=.9)
    assert result['status']=='unobserved_adjacency' and np.array_equal(result['state'],old)


def test_native_successor_accepts_unique_contiguous_observation_without_graph_write():
    import numpy as np
    from tools.probes.deep_research.versioned_routes import preview_observed_successor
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


def test_readonly_route_exact_recalled_identity_and_clocks():
    for seed in range(5,10):
        d,q,recall,route=fixture(seed);h=d.episodic
        assert h.vsa_dht.episode_slot_codes[0]==h.vsa_dht.episode_slot_codes[1]
        assert set(recall.recalled_episode_ids)=={0,1}
        before=_sha(d);rng=torch.get_rng_state().clone()
        result=route.report(h,recall.recalled_episode_ids)
        assert result['status']=='eligible_recalled_version'
        assert result['selected_episode_id']==1 and not result['injected_episode_ids']
        assert replace(route,valid_at=0).report(h,[0,1])['selected_episode_id']==0
        assert replace(route,known_at=1).report(h,[0,1])['selected_episode_id']==0
        assert route.report(h,[0])['status']=='selected_version_not_recalled'
        assert route.report(h,[])['selected_episode_id'] is None
        contested=replace(route,versions=(route.versions[0],replace(route.versions[1],supersedes=None)))
        assert contested.report(h,[0,1])['status']=='contested'
        assert _sha(d)==before and torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize('tamper',['target','query','source','codes','owner_alias','evicted','chronology_duplicate'])
def test_readonly_route_tamper_abstains(tamper):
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
    result=route.report(h,rec.recalled_episode_ids)
    assert result['status'] in ('binding_unavailable','binding_changed')
    assert result['selected_episode_id'] is None and _sha(d)==before


def test_binding_checks_scope_and_incomplete_address_receipts_offline():
    d,q,rec,route=fixture();h=d.episodic
    with pytest.raises(ValueError):capture_native_version_binding(h,replace(route.versions[1],episode_id='01'))
    with pytest.raises(ValueError):capture_native_version_binding(h,replace(route.versions[1],source_id='c'*64))
    with pytest.raises(ValueError):replace(route,bindings=route.bindings[:1])
    with pytest.raises(ValueError):replace(route,bindings=(replace(route.bindings[0],native_episode_id=1),route.bindings[1]))
    with pytest.raises(ValueError):replace(route,valid_at=True)
    h.episodes[1][5].pop('query_context')
    before=_sha(h)
    with pytest.raises(ValueError):capture_native_version_binding(h,route.versions[1])
    assert _sha(h)==before
