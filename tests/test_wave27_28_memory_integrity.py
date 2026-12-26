"""CPU regressions for DHT identity/transactions and sensory onset integrity."""
from copy import deepcopy

import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.memory.hippocampus import Hippocampus, SBCVSAShardedHippocampus
from ziwago.cognition.language.event_address import _sites, reinstate


def _dht(capacity=8):
    return SBCVSAShardedHippocampus(n_shards=4, n_blocks=16, block_len=64,
                                  shard_capacity=capacity, seed=3)


def _codes():
    return [tuple([i] * 16) for i in range(4)]


def test_ppr_same_logical_sha_same_recall_and_path():
    h = DualHippocampus(HippocampusCfg(n_ec=32, n_dg=96, n_ca3=64), input_dim=32, seed=0)
    dht = h.episodic.vsa_dht
    for _ in range(3):
        dht.store_composite_episode(_codes(), concepts=['a', 'b'])
    results = []
    for graph in ({0:{1:1.,2:1.},1:{},2:{}}, {0:{2:1.,1:1.},1:{},2:{}}):
        dht.ppr_adj = graph
        dht._ppr_incoming = None
        results.append((data_sha256(export_runtime_tree(h)),
                        dht.ppr_associative_recall(seed_episode_ids=[0], top_k=1)))
    assert results[0] == results[1]
    assert results[0][1]['ranked_episode_ids'] == [1]
    assert results[0][1]['multi_hop_chain_ids'] == [0,1]


def test_ppr_parent_and_concept_path_ties_have_canonical_order():
    dht = _dht()
    for _ in range(4):
        dht.store_composite_episode(_codes())
    results = []
    for children, concept_children in (({1:1.,2:1.}, {'b':1.,'c':1.}),
                                       ({2:1.,1:1.}, {'c':1.,'b':1.})):
        dht.ppr_adj = {0:children, 1:{3:1.}, 2:{3:1.}, 3:{}}
        dht.concept_adj = {'a':concept_children,'b':{'d':1.},'c':{'d':1.},'d':{}}
        dht.concept_to_episodes = {'a':[0]}
        results.append(dht.ppr_associative_recall(seed_concepts=['a'], top_k=4))
    assert results[0] == results[1]
    assert results[0]['multi_hop_chain_ids'] == [0,1,3]
    assert results[0]['concept_chain'] == ['a','b','d']


def test_ppr_ranked_disconnected_seeds_are_not_chain():
    dht = _dht()
    for _ in range(3):
        dht.store_composite_episode(_codes())
    dht.ppr_adj = {0:{}, 1:{}, 2:{}}
    out = dht.ppr_associative_recall(seed_episode_ids=[2,1,0])
    assert out['ranked_episode_ids'] == [0,1,2]
    assert out['multi_hop_chain_ids'] == []


@pytest.mark.parametrize('bad_codes,kw', [
    ([(0,)*16, (1,)], {}), ([], {}), ([(64,)*16], {}),
    ([(0.2,)*16], {}), ([(0,)*16], {'salience':float('nan')}),
    ([(0,)*16], {'ca1_mismatch':float('inf')}),
    ([(0,)*16], {'concepts':[['unhashable']]}),
    ([(0,)*16], {'concepts':'not-a-list'}),
])
def test_dht_invalid_store_cannot_evict_or_partially_index(bad_codes, kw):
    dht = _dht(capacity=1)
    assert dht.store_composite_episode(_codes(), concepts=['existing']) == 0
    before = deepcopy(vars(dht))
    with pytest.raises(ValueError):
        dht.store_composite_episode(bad_codes, **kw)
    assert vars(dht) == before
    assert dht.store_composite_episode(_codes(), concepts=['valid-next']) == 1
    assert list(dht.episodes_vsa) == [1]


def _hippo(capacity):
    h = Hippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64), seed=13)
    h.vsa_dht = _dht(capacity)
    return h


def _episode(h, name, **extra):
    ec = torch.ones(1,h.cfg.n_ec)
    dg = torch.ones(1,h.cfg.n_dg)
    ca3 = torch.ones(1,h.cfg.n_ca3)
    context = torch.ones(h.cfg.n_ec)
    return (ec,dg,ca3,0.5,0.2,dict(query=torch.ones(64), target_ids=[1],key=name,
                                  query_context=context, concepts=[name], **extra))


def _index(h, ep):
    return h.vsa_dht.store_composite_episode(
        h.modality_codes(*ep[:3],context=ep[5]['query_context']),
        concepts=ep[5]['concepts'])


def test_repair_reserves_later_valid_owner_before_earlier_legacy():
    h = _hippo(4)
    legacy, owner = _episode(h,'legacy'), _episode(h,'owner')
    original_id = _index(h, owner)
    owner[5]['dht_episode_id'] = original_id
    h.episodes = [legacy,owner]
    out = h.repair_language_episode_dht_links()
    assert owner[5]['dht_episode_id'] == original_id
    assert legacy[5]['dht_episode_id'] != original_id
    assert h.vsa_dht.episode_to_concepts[original_id] == ['owner']
    assert out['new_dht_entries'] == 1 and out['unlinked_remaining'] == 0


def test_repair_at_capacity_keeps_owner_and_removes_stale_pointer():
    h = _hippo(1)
    legacy, owner = _episode(h,'legacy',dht_episode_id=999), _episode(h,'owner')
    original_id = _index(h, owner)
    owner[5]['dht_episode_id'] = original_id
    h.episodes = [legacy,owner]
    before = deepcopy(vars(h.vsa_dht))
    out = h.repair_language_episode_dht_links()
    assert 'dht_episode_id' not in legacy[5]
    assert owner[5]['dht_episode_id'] == original_id
    assert vars(h.vsa_dht) == before
    assert out['capacity_skipped'] == 1 and out['unlinked_remaining'] == 1


def test_repair_conflicting_explicit_owners_not_guessed():
    h = _hippo(4)
    a,b = _episode(h,'a'),_episode(h,'b')
    shared = _index(h,a)
    a[5]['dht_episode_id'] = b[5]['dht_episode_id'] = shared
    h.episodes = [a,b]
    out = h.repair_language_episode_dht_links()
    assert 'dht_episode_id' not in a[5] and 'dht_episode_id' not in b[5]
    assert out['ambiguous_explicit_ids'] == 1 and out['unlinked_remaining'] == 2
    assert list(h.vsa_dht.episodes_vsa) == [shared]


def test_theta_gate_covers_concept_only_ppr_and_diagnostic_bypass(monkeypatch):
    dual = DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64), input_dim=32, seed=0)
    for cs in (['a','b'],['b','c']):
        dual.episodic.vsa_dht.store_composite_episode(_codes(), concepts=cs)
    q = torch.ones(1,32)
    # Force vector miss while the real concept PPR graph succeeds.
    monkeypatch.setattr(dual.episodic.vsa_dht,'retrieve_multiprobe',lambda *a,**kw:
                        dict(top_episode_ids=[],top_scores=[],n_probes_used=1))
    assert dual.theta.retrieval_allowed()
    first = dual.verify(q, concepts=['a'], theta_gate=True)
    assert first['ppr_status'] == 'seeded' and first['theta_gate']['retrieved_in_cycle']
    assert not first['recalled_episode_ids']
    second = dual.verify(q, concepts=['a'], theta_gate=True)
    assert not second['theta_gate']['allowed']
    assert second['ppr_status'] == 'no_seed'
    assert second['concept_chain'] == second['multi_hop_chain_ids'] == []
    diagnostic = dual.verify(q, concepts=['a'], theta_gate=False)
    assert diagnostic['ppr_status'] == 'seeded'


def _onset(query):
    return dict(query=query, target_ids=[1],key='onset',learning_receipt={
        'event_id':'example', 'window_offset':0,'cue_sites':_sites('apple orange'),
        'target_position':0,'target_token_id':1,'prefix_ids':[],
        'loss_status':'eventless','loss':None})


def test_corrupt_legacy_onset_only_rejected_when_it_wins():
    sensory = torch.arange(1,65,dtype=torch.float32)
    e = (None,None,None,0.,0.,_onset(torch.zeros(64)))
    good = torch.nn.functional.normalize(sensory,dim=0)
    result, report = reinstate([e], 'volcano meteor', good, sensory)
    assert torch.allclose(result,good)
    assert report['memory_share'] == 0 and report['event_id'] is None
    with pytest.raises(ValueError,match='Corrupt episode query'):
        reinstate([e], 'apple orange', good, sensory)


def test_invalid_new_indexed_onset_is_rejected_before_episode_storage():
    h = _hippo(4)
    ep = _episode(h,'unused')
    with pytest.raises(ValueError,match='finite nonzero query'):
        h.store_episode(*ep[:3],error=.1,uncertainty=.2,
                        language_payload=_onset(torch.zeros(64)))
    assert not h.episodes and not h.vsa_dht.episodes_vsa


def test_hippocampus_invalid_dht_metadata_cannot_mutate_replay_buffer():
    h = _hippo(1)
    ep = _episode(h,'unused')
    assert h.store_episode(*ep[:3],error=.1,uncertainty=.2,concepts=['initial'])
    before = data_sha256(export_runtime_tree(h))
    with pytest.raises(ValueError,match='Invalid DHT concepts'):
        h.store_episode(*ep[:3],error=.1,uncertainty=.2,concepts=[['invalid']])
    assert data_sha256(export_runtime_tree(h)) == before
