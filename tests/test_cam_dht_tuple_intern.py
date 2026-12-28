"""Bounded native detached DHT compaction, including real eviction."""
import copy
import pytest
import torch
from tools.probes.cam_research import cam_dht_tuple_intern as comp
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus


def make(n=64, capacity=64):
    h=SBCVSAShardedHippocampus(n_blocks=16,block_len=64,seed=987,shard_capacity=capacity)
    g=torch.Generator().manual_seed(987)
    def codes():return [tuple(torch.randint(0,64,(16,),generator=g).tolist()) for _ in range(4)]
    for i in range(n):h.store_composite_episode(codes(),salience=.5+i%5*.1,ca1_mismatch=.2,concepts=['a',str(i%3)])
    return h,codes


def compact(h,**kw):
    return comp.intern_native_dht_codes(h,expected_sha256=comp.logical_owner_sha256(h),disposable=True,quiescent=True,**kw)


def compare(a,b):
    assert comp.logical_owner_sha256(a)==comp.logical_owner_sha256(b)
    for eid in sorted(a.episodes_vsa):
        q=a.episode_slot_codes[eid]
        assert a.retrieve_multiprobe(q,ca1_mismatch=.25,top_k=3)==b.retrieve_multiprobe(q,ca1_mismatch=.25,top_k=3)
        assert a.ppr_associative_recall(query_slot_codes=q,top_k=3)==b.ppr_associative_recall(query_slot_codes=q,top_k=3)
    assert comp.logical_owner_sha256(a)==comp.logical_owner_sha256(b)


def test_actual_native_compaction_eviction_and_subsequent_writes():
    h,codes=make();o=copy.deepcopy(h);compare(h,o)
    old=comp.logical_owner_sha256(o);r=compact(o)
    assert r['logical_sha256']==old and r['after']['unique_tuple_owners']==r['after']['unique_values']
    assert r['after']['tuple_shallow_bytes']<r['before']['tuple_shallow_bytes']
    assert r['after']['references']==r['before']['references']
    compare(h,o)
    for _ in range(3):
        q=codes();ids=[x.store_composite_episode(q,salience=.8,ca1_mismatch=.2,concepts=['new','a']) for x in (h,o)]
        assert ids[0]==ids[1] and len(o.episodes_vsa)==64
    assert set(o.episodes_vsa)==set(range(3,67)) and o.next_ep_id==67
    compare(h,o)


@pytest.mark.parametrize('bad',[{'max_refs':1},{'max_elements':1},{'max_staging_bytes':1},{'max_refs':True}])
def test_budget_refusal_before_mutation(bad):
    h,_=make(3,4);before=comp.logical_owner_sha256(h);ids=tuple(id(getattr(h,k)) for k in ('episode_slot_codes','episodes_vsa','shard_buckets'))
    with pytest.raises(ValueError):compact(h,**bad)
    assert comp.logical_owner_sha256(h)==before and ids==tuple(id(getattr(h,k)) for k in ('episode_slot_codes','episodes_vsa','shard_buckets'))


def test_owner_attestation_complete_counter_digest_and_bad_code():
    h,_=make(3,4);old=comp.logical_owner_sha256(h)
    for kwargs in ({'disposable':True},{'quiescent':True}):
        with pytest.raises(ValueError,match='ownership'):comp.intern_native_dht_codes(h,expected_sha256=old,**kwargs)
    h.gamma_tick_counter+=1
    with pytest.raises(ValueError,match='digest'):comp.intern_native_dht_codes(h,expected_sha256=old,disposable=True,quiescent=True)
    h.gamma_tick_counter-=1;assert comp.logical_owner_sha256(h)==old
    slots=h.episode_slot_codes[0];h.episode_slot_codes[0]=(tuple([True]+list(slots[0][1:])),)+slots[1:]
    with pytest.raises(ValueError,match='canonical native code'):comp.logical_owner_sha256(h)


@pytest.mark.parametrize('failure_call',[2,4])
def test_staged_or_committed_fault_restores_original_containers(monkeypatch,failure_call):
    h,_=make(3,4);old=comp.logical_owner_sha256(h);original=comp._digest;calls=[]
    ids=tuple(id(getattr(h,k)) for k in ('episode_slot_codes','episodes_vsa','shard_buckets'))
    def fault(state):
        calls.append(True)
        if len(calls)==failure_call:raise RuntimeError('injected digest failure')
        return original(state)
    monkeypatch.setattr(comp,'_digest',fault)
    with pytest.raises(RuntimeError,match='injected digest failure'):
        comp.intern_native_dht_codes(h,expected_sha256=old,disposable=True,quiescent=True)
    assert original(vars(h))==old and ids==tuple(id(getattr(h,k)) for k in ('episode_slot_codes','episodes_vsa','shard_buckets'))


def test_low_budget_refuses_before_copy_or_digest(monkeypatch):
    h,_=make(3,4);old=comp.logical_owner_sha256(h)
    def forbidden(*args):raise AssertionError('digest must not start')
    monkeypatch.setattr(comp,'_digest',forbidden)
    with pytest.raises(ValueError,match='staging budget'):
        comp.intern_native_dht_codes(h,expected_sha256=old,disposable=True,quiescent=True,max_staging_bytes=1)
    with pytest.raises(ValueError,match='reference/element budget'):
        comp.intern_native_dht_codes(h,expected_sha256=old,disposable=True,quiescent=True,max_refs=1)
