"""Native memory identity/CA3 regression and strictly offline address probe."""
from copy import deepcopy

import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.address_diagnostics import probe_residual_addresses
from ziwago.memory.hippocampus import Hippocampus, SBCVSAShardedHippocampus
from ziwago.memory.modern_hopfield_ca3 import ModernHopfieldCA3
from ziwago.organism.trainer_handoff import data_sha256


def _sha(owner):
    return data_sha256(export_runtime_tree(owner))


def _hippo():
    return Hippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),seed=3)


def _codes(offset=0):
    return [((offset+i)%64,)*16 for i in range(4)]


@pytest.mark.parametrize('capacity',[1,8])
@pytest.mark.parametrize('next_id',[0,-1,True])
def test_invalid_allocator_cannot_overwrite_or_evict_address(capacity,next_id):
    d=SBCVSAShardedHippocampus(shard_capacity=capacity)
    d.store_composite_episode(_codes());d.next_ep_id=next_id
    before=_sha(d)
    with pytest.raises(ValueError,match='allocator'):
        d.store_composite_episode(_codes(32))
    assert _sha(d)==before
    assert d.retrieve_multiprobe(_codes())['top_episode_ids']==[0]


def test_allocator_cannot_reuse_historical_gap_below_live_maximum():
    d=SBCVSAShardedHippocampus(shard_capacity=8)
    for i in range(3):d.store_composite_episode(_codes(i))
    d._evict_episode(1);d.next_ep_id=1;before=_sha(d)
    with pytest.raises(ValueError,match='allocator'):
        d.store_composite_episode(_codes(32))
    assert _sha(d)==before


def test_outer_episode_store_rejects_bad_allocator_before_replay_mutation():
    h=_hippo();ec=torch.ones(1,32);dg=torch.ones(1,96);ca3=torch.ones(1,64)
    h.store_episode(ec,dg,ca3,1,.1,language_payload={'query':torch.ones(64),'target_ids':[1],'key':'first'})
    h.vsa_dht.next_ep_id=0;before=_sha(h)
    with pytest.raises(ValueError,match='allocator'):
        h.store_episode(ec*2,dg,ca3,1,.1,language_payload={'query':torch.ones(64),'target_ids':[2],'key':'second'})
    assert _sha(h)==before
    assert len(h.episodes)==len(h.vsa_dht.episodes_vsa)==1


def test_legacy_same_id_stale_bucket_does_not_mask_genuine_entry_or_vote():
    d=SBCVSAShardedHippocampus(n_shards=1,shard_capacity=8)
    old,good=(0,)*16,(32,)*16
    ep=d.store_composite_episode([good])
    bucket=d._lsh_bucket(good);assert bucket==d._lsh_bucket(old)
    good_result=d.retrieve_multiprobe([good])
    d.shard_buckets[0][bucket][:0]=[(ep,old,1.),(ep,good,999.)]
    assert d.retrieve_multiprobe([old])['top_episode_ids']==[]
    result=d.retrieve_multiprobe([good])
    assert result['top_episode_ids']==good_result['top_episode_ids']==[ep]
    assert result['top_scores']==good_result['top_scores']
    assert result['inspected_records']==good_result['inspected_records']+2


def test_saturated_ca3_bad_width_raises_before_decay_or_association():
    h=_hippo()
    for i in range(h.capacity):h.ca3_store(torch.arange(64,dtype=torch.float).roll(i))
    before=_sha(h)
    with pytest.raises(ValueError,match='population width'):
        h.ca3_store(torch.arange(63,dtype=torch.float))
    assert _sha(h)==before
    with pytest.raises(ValueError,match='population width'):
        h.ca3_store_pair(torch.arange(64,dtype=torch.float),torch.arange(63,dtype=torch.float))
    assert _sha(h)==before


@pytest.mark.parametrize('method',['store_pair','store_sequence'])
@pytest.mark.parametrize('bad',[torch.ones(3),torch.full((4,),float('nan'))])
def test_optional_modern_ca3_rejected_pair_keeps_both_old_key_and_value(method,bad):
    m=ModernHopfieldCA3(4,4); old=torch.tensor([0.,1.,0.,1.]);new=1-old
    m.store_auto(old);writer=getattr(m,method);writer(old,new);before=_sha(m)
    with pytest.raises(ValueError):writer(new,bad)
    assert _sha(m)==before
    with pytest.raises(ValueError):m.store_auto(torch.full((4,),float('nan')))
    assert _sha(m)==before


def test_ppr_receipt_states_actual_iterations_and_rejects_nonfinite_controls():
    d=SBCVSAShardedHippocampus();d.store_composite_episode(_codes())
    assert d.ppr_associative_recall(seed_episode_ids=[0],max_iters=0)['iterations']==1
    assert d.ppr_associative_recall()['iterations']==0
    before=_sha(d)
    with pytest.raises(ValueError):d.ppr_associative_recall(seed_episode_ids=[0],damping=float('nan'))
    with pytest.raises(ValueError):d.retrieve_multiprobe(_codes(),ca1_mismatch=float('nan'))
    assert _sha(d)==before


def test_unsupported_replay_shard_geometry_fails_before_counter_or_store():
    d=SBCVSAShardedHippocampus(n_shards=5);before=_sha(d)
    with pytest.raises(ValueError):d.store_composite_episode(_codes())
    with pytest.raises(ValueError):d.two_clock_replay_step(0)
    assert _sha(d)==before


@pytest.mark.parametrize('shard,width',[(0,32),(1,96),(2,64),(3,32)])
def test_offline_residual_probe_resolves_synthetic_blind_address_without_state_changes(shard,width):
    d=SBCVSAShardedHippocampus();sampled={(17*b+13*shard)%width for b in range(d.n_blocks)}
    unseen=sorted(set(range(width))-sampled)
    # Four distinct points whose only differing coordinates are unseen.
    refs=torch.zeros(4,width)
    for i in range(1,4):refs[i,unseen[i-1]]=1
    before=_sha(d);rng=torch.random.get_rng_state().clone()
    report=probe_residual_addresses(d,refs,refs.clone(),[0,1,2,3],source_sha256='a'*64,shard_idx=shard,projection_dim=8)
    assert _sha(d)==before and torch.equal(torch.random.get_rng_state(),rng)
    assert report==probe_residual_addresses(d,refs,refs.clone(),[0,1,2,3],source_sha256='a'*64,shard_idx=shard,projection_dim=8)
    assert report['distinct_native_addresses']==1 and report['same_address_reference_pairs']==6
    assert report['native_omitted_coordinates']==len(unseen)
    assert [r['projected_rank_within_address'] for r in report['rows']]==[1]*4
    assert [r['projected_target_distance_ties'] for r in report['rows']]==[1]*4
    other=probe_residual_addresses(d,refs,refs.clone(),[0,1,2,3],source_sha256='b'*64,shard_idx=shard,projection_dim=8)
    assert other['basis_sha256_fp64le']!=report['basis_sha256_fp64le']


def test_residual_probe_never_claims_out_of_address_recovery():
    d=SBCVSAShardedHippocampus();refs=torch.zeros(1,32);q=torch.ones(1,32)
    report=probe_residual_addresses(d,refs,q,[0],source_sha256='f'*64,shard_idx=0,projection_dim=8)
    row=report['rows'][0]
    assert row['target_in_exact_address'] is False
    assert row['projected_rank_within_address'] is None


def test_shared_exact_similarity_matches_uncached_hook_on_repeated_codes_and_ties():
    d=SBCVSAShardedHippocampus(shard_capacity=128)
    for i in range(64):d.store_composite_episode(_codes(i%4),salience=1+i%3)
    before=_sha(d)
    query=_codes(0)
    cached=[d.retrieve_multiprobe(query,ca1_mismatch=m,top_k=k)
            for m in (.1,.4,.9) for k in (1,5,64)]
    native=d.block_similarity;calls=[]
    def hook(*args,**kwargs):
        calls.append(1)
        return native(*args,**kwargs)
    d.block_similarity=hook
    plain=[d.retrieve_multiprobe(query,ca1_mismatch=m,top_k=k)
           for m in (.1,.4,.9) for k in (1,5,64)]
    del d.block_similarity
    assert calls and cached==plain and _sha(d)==before


def test_read_only_transition_audit_distinguishes_observation_from_insertion_order():
    from ziwago.memory.address_diagnostics import audit_dht_transition_provenance
    h=_hippo(); ec=torch.ones(1,32);dg=torch.ones(1,96);ca3=torch.ones(1,64)
    def episode(traj,step,tick,prev):
        return {'source_sha256':'a'*64,'trajectory_id':traj,'step':step,'tick':tick,'previous_tick':prev}
    rows=[episode('A',0,10,None),episode('B',0,20,None),episode('A',1,30,10),None]
    ids=[]
    for i,rec in enumerate(rows):
        h.store_episode(ec,dg,ca3,1,.1,language_payload={'query':torch.ones(64),'target_ids':[i],'key':str(i)},chronology=rec)
        ids.append(h.episodes[-1][5]['dht_episode_id'])
    d=h.vsa_dht;d.link_episodes(ids[0],ids[2]);before=_sha(h)
    report=audit_dht_transition_provenance(h);classes=report['link_classes']
    assert classes['consistent_forward_observation']>=1
    assert classes['consistent_reverse_observation']>=1
    assert classes['different_source_or_trajectory']>=1
    assert classes['missing_or_ambiguous_provenance']>=1
    assert sum(classes.values())==sum(len(v) for v in d.ppr_adj.values())
    assert _sha(h)==before
