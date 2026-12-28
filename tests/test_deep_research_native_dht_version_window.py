import dataclasses,math
import pytest,torch
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus as DHT
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT,WindowLimits

S='a'*64

def q(i=0):return tuple(tuple((i+3*j+s)%64 for j in range(16)) for s in range(4))
def state(d):return data_sha256(export_runtime_tree(d))
def oracle(d,code,k=5):
    out=[]
    for eid,(_,sal) in d.episodes_vsa.items():
        score=0.;hits=0
        for i,(query,source) in enumerate(zip(code,d.episode_slot_codes[eid],strict=True)):
            sim=d.block_similarity(query,source,sparse_activity=i==1)
            if sim>=.25:score+=sim*(1.+.05*sal);hits+=1
        if hits:out.append((eid,score,hits))
    return tuple(sorted(out,key=lambda a:(-a[1],a[0]))[:k])

def owner(cap=8):return DHT(shard_capacity=cap)
def window(d,limits=WindowLimits()):return VersionedExactDHT(d,scope=S,limits=limits,quiescent=True)


def test_actual_native_physical_store_eviction_retract_and_stale_query_receipt():
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5867).episodic;d=h.vsa_dht;d.shard_capacity=4;g=torch.Generator().manual_seed(7);w=window(d);queries=[];previous=None
    for i in range(9):
        u=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False);old=w.revision;ids=set(d.episodes_vsa);ep=d.next_ep_id
        assert h.store_episode(u.ec,u.dg,u.ca3,error=.3,uncertainty=.3,context=h._context_ema)
        qq=h.modality_codes(u.ec,u.dg,u.ca3,context=h._context_ema);queries.append(qq);new=set(d.episodes_vsa);assert ep in new and not w.current(d,old)
        before=state(d)
        with pytest.raises(ValueError,match='stale'):w.query(d,qq,expected_revision=old)
        rev=w.refresh(d,expected_revision=old,added=tuple(sorted(new-ids)),removed=tuple(sorted(ids-new)));assert state(d)==before and rev!=old
        a=w.query_window(d,queries,expected_revision=rev);b=w.query_window(d,queries,expected_revision=rev,deduplicate=True)
        assert a.receipts==b.receipts and not a.execution_permitted
        for src,receipt in zip(queries,b.receipts,strict=True):assert receipt.hits==oracle(d,src) and w.validate_receipt(d,src,receipt)
        if previous is not None:
            with pytest.raises(ValueError,match='stale'):w.validate_receipt(d,*previous)
        previous=(qq,b.receipts[-1]);assert state(d)==before
    oldest=min(d.episodes_vsa);old=w.revision;d._evict_episode(oldest);rev=w.refresh(d,expected_revision=old,added=(),removed=(oldest,));assert all(oldest!=r[0] for r in w.query(d,queries[-1],expected_revision=rev).hits)


def test_ties_dg_inactivity_dedup_and_result_tampering():
    d=owner();zero=tuple((32+3*j)%64 for j in range(16));code=list(q());code[1]=zero;code=tuple(code)
    for _ in range(3):d.store_composite_episode(code,salience=1.)
    w=window(d);r=w.query_window(d,(code,code,q(19)),expected_revision=w.revision,deduplicate=True,top_k=3)
    assert r.unique==2 and r.scored_residents==6 and r.receipts[0].hits==oracle(d,code,3)
    assert [z[0] for z in r.receipts[0].hits]==[0,1,2] and all(z[2]==3 for z in r.receipts[0].hits)
    assert r.receipts[0] is not r.receipts[1]
    with pytest.raises(ValueError,match='invalid query receipt'):w.validate_receipt(d,code,dataclasses.replace(r.receipts[0],hits=()))
    with pytest.raises(ValueError):w.validate_receipt(d,q(19),r.receipts[0])


def test_same_value_foreign_survivor_and_allocator_gap_fail_closed():
    d=owner(4);other=owner(4)
    for i in range(2):d.store_composite_episode(q(i));other.store_composite_episode(q(i))
    w=window(d);old=w.revision
    with pytest.raises(ValueError):w.query(other,q(),expected_revision=old)
    original=d.episodes_vsa[0];d.episodes_vsa[0]=tuple(list(original));assert not w.current(d,old);new=d.store_composite_episode(q(2))
    with pytest.raises(ValueError,match='survivor'):w.refresh(d,expected_revision=old,added=(new,),removed=())
    assert w.revision==old;d.episodes_vsa[0]=original;rev=w.refresh(d,expected_revision=old,added=(new,),removed=())
    ghost=d.store_composite_episode(q(3));d._evict_episode(ghost)
    assert not w.current(d,rev)
    with pytest.raises(ValueError):w.query(d,q(),expected_revision=rev)
    new=d.store_composite_episode(q(4))
    with pytest.raises(ValueError,match='allocation'):w.refresh(d,expected_revision=rev,added=(new,),removed=())
    assert w.revision==rev


def test_wrong_bucket_even_if_live_membership_seen_and_duplicate_refusal():
    d=owner();code=q(2);eid=d.store_composite_episode(code);w=window(d);old=w.revision
    shard=d.shard_buckets[0];old_bucket=next(iter(shard));entry=shard[old_bucket][0];incorrect=next(k for k in range(d.n_lsh_buckets) if k not in shard)
    # Move one current row to the wrong bucket; it still has real source and live salience.
    del shard[old_bucket];shard[incorrect]=[entry];assert d._current_bucket_entry(0,*entry)
    assert not w.current(d,old)
    with pytest.raises(ValueError,match='wrong/duplicate/stale'):window(d)
    del shard[incorrect];shard[old_bucket]=[entry];shard[old_bucket].append(entry)
    with pytest.raises(ValueError):window(d)


def test_preallocation_and_stale_different_bucket_container_refuse():
    d=owner();d.store_composite_episode(q(0));d.store_composite_episode(q(1));before=state(d)
    for lim in (WindowLimits(max_residents=1),WindowLimits(max_symbols=1),WindowLimits(max_index_bytes=1)):
        with pytest.raises(ValueError,match='budget'):window(d,lim)
        assert state(d)==before
    w=window(d,WindowLimits(max_queries=2,max_hits=1));rev=w.revision
    with pytest.raises(ValueError,match='budget'):w.query_window(d,(q(),q()),expected_revision=rev)
    with pytest.raises(ValueError,match='budget'):w.query_window(d,(q(),q(),q()),expected_revision=rev,top_k=1)
    bad=[list(x) for x in q()];bad[0][0]=True
    with pytest.raises(ValueError,match='canonical query'):w.query(d,bad,expected_revision=rev,top_k=1)
    assert state(d)==before
    shard=d.shard_buckets[0];bid=next(iter(shard));shard[bid]=list(shard[bid]);assert not w.current(d,rev)


def test_stale_salience_bits_negative_zero_and_missing_secondary():
    d=owner();eid=d.store_composite_episode(q(5),salience=0.);w=window(d);shard=d.shard_buckets[0];bid=next(iter(shard));orig=shard[bid][0];shard[bid][0]=(eid,orig[1],-0.)
    assert d._current_bucket_entry(0,*shard[bid][0]) and not w.current(d,w.revision)
    with pytest.raises(ValueError,match='stale membership payload'):window(d)
    shard[bid][0]=orig
    if len(shard)>1:
        del shard[next(k for k in shard if k!=bid)]
        with pytest.raises(ValueError,match='incomplete'):window(d)


def test_close_compact_reopen_and_actual_next_native_write_without_outstanding_aliases():
    from tools.probes.cam_research.cam_dht_tuple_intern import logical_owner_sha256,intern_native_dht_codes
    d=owner(8)
    for _ in range(5):d.store_composite_episode(q(2))
    w=window(d);rev=w.revision;r=w.query(d,q(2),expected_revision=rev);digest=logical_owner_sha256(d)
    w.close(d,expected_revision=rev);assert not w.current(d,rev)
    with pytest.raises(ValueError):w.query(d,q(2),expected_revision=rev)
    result=intern_native_dht_codes(d,expected_sha256=digest,disposable=True,quiescent=True)
    assert logical_owner_sha256(d)==digest
    fresh=window(d);assert fresh.revision!=rev and fresh.query(d,q(2),expected_revision=fresh.revision).hits==r.hits
    with pytest.raises(ValueError,match='stale'):fresh.validate_receipt(d,q(2),r)
    prior=fresh.revision;eid=d.store_composite_episode(q(3));now=fresh.refresh(d,expected_revision=prior,added=(eid,),removed=());assert fresh.query(d,q(3),expected_revision=now).hits==oracle(d,q(3))


def test_restored_equal_state_foreign_owner_and_reopen_stale_result():
    from ziwago.cortex.moe_cortex import load_runtime_tree
    d=owner();d.store_composite_episode(q());w=window(d);rev=w.revision;receipt=w.query(d,q(),expected_revision=rev);other=load_runtime_tree(None,export_runtime_tree(d),_remove_missing_attributes=True)
    assert state(other)==state(d) and other is not d
    with pytest.raises(ValueError):w.query(other,q(),expected_revision=rev)
    w.close(d,expected_revision=rev);r=window(other);assert r.revision!=rev and r.query(other,q(),expected_revision=r.revision).hits==receipt.hits
    with pytest.raises(ValueError):r.validate_receipt(other,q(),receipt)
