import pytest,torch
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.tensor_tree_history import TensorTreeHistory,TensorTreeHistoryReader,sha,MAX_PAYLOAD_MEMO_ENTRIES
from tools.probes.deep_research.owner_archive.prepared_owner_archive import _Freezer,_FrozenTensorIndex,PreparedOwnerArchive
from tools.probes.deep_research.owner_archive.owner_restore_contract import tensor_layout_sha256,restore_prepared_archive_into
from test_research_prepared_owner_archive import archive,owner,bind,head,state,unchanged,S


def frozen(blob,*,decoded=65536,work=None):
    r=TensorTreeHistoryReader(blob,sha(blob),max_decoded_bytes=decoded,max_decode_work_bytes=work)
    f=_Freezer(100000);return _FrozenTensorIndex(r.blob,f.freeze(r.records),f.freeze(r.frames),r.max_decoded_bytes,r.max_decode_work_bytes,r.max_nodes,r.max_tree_depth)


def chain():
    g=torch.Generator().manual_seed(584);x=torch.randint(0,256,(4096,),generator=g,dtype=torch.uint8);y=x.clone();y[0]^=1
    h=TensorTreeHistory(max_delta_depth=3,compress_metadata=True);h.append({'a':x});h.append({'a':y,'alias':y,'distinct':y.clone(),'ancestor':x.clone()});b=h.pack()
    r=frozen(b);assert any(rec[0]['codec']=='xor_ref' for rec in r.records.values());return b


def test_exact_payload_memo_preserves_aliases_and_logical_ancestor_work():
    b=chain();r=frozen(b);orig,stats=r.frame(1,return_stats=True);memo,m=r.frame(1,payload_memo_bytes=8192,return_stats=True)
    assert data_sha256(orig)==data_sha256(memo) and tensor_layout_sha256(orig)==tensor_layout_sha256(memo)
    assert memo['a'] is memo['alias'] and memo['a'] is not memo['distinct']
    assert stats['logical_work_bytes']==m['logical_work_bytes']==20480
    assert stats['physical_payload_work_bytes']==20480 and m['physical_payload_work_bytes']==8192
    assert m['memo_retained_bytes']==8192 and m['memo_entries']==2 and m['memo_hits']==2
    memo['a'].zero_();assert not torch.equal(memo['a'],memo['distinct'])
    again,st=r.frame(1,payload_memo_bytes=8192,return_stats=True);assert st==m and data_sha256(again)==data_sha256(orig)
    limited,l=r.frame(1,payload_memo_bytes=4096,return_stats=True);assert data_sha256(limited)==data_sha256(orig) and l['memo_retained_bytes']<=4096 and l['logical_work_bytes']==20480


@pytest.mark.parametrize('cap',[0,4096,8192])
def test_logical_budget_edge_remains_exact_even_when_ancestors_are_cached(cap):
    b=chain()
    bad=frozen(b,work=20479)
    with pytest.raises(ValueError,match='work budget'):bad.frame(1,payload_memo_bytes=cap)
    good=frozen(b,work=20480);_,s=good.frame(1,payload_memo_bytes=cap,return_stats=True);assert s['logical_work_bytes']==20480


def test_bounded_entries_no_zero_payloads_and_no_mutable_index_opt_in():
    h=TensorTreeHistory();h.append([torch.tensor([i],dtype=torch.int64) for i in range(300)]+[torch.empty(0,dtype=torch.int64)]);b=h.pack();r=frozen(b)
    a,st=r.frame(0,payload_memo_bytes=4096,return_stats=True);assert len(a)==301 and st['memo_entries']==MAX_PAYLOAD_MEMO_ENTRIES and st['memo_retained_bytes']==8*MAX_PAYLOAD_MEMO_ENTRIES
    for cap in (True,-1,65537):
        with pytest.raises(ValueError,match='memo budget'):r.frame(0,payload_memo_bytes=cap)
    raw=TensorTreeHistoryReader(b,sha(b))
    with pytest.raises(ValueError,match='immutable index'):raw.frame(0,payload_memo_bytes=1)


@pytest.mark.parametrize('split',[False,True])
def test_prepared_checked_receiver_opt_in_with_memo_and_guard_failure(split):
    b,h,zs=archive(split);p=PreparedOwnerArchive(b,S,h);r=owner();intent=bind(r,h,1);old=state(r)
    with pytest.raises(ValueError,match='memo budget'):restore_prepared_archive_into(r,p,1,binding=intent,payload_memo_bytes=5*1024*1024)
    unchanged(r,old);assert not intent.consumed
    restore_prepared_archive_into(r,p,1,binding=intent,payload_memo_bytes=256*1024);assert intent.consumed and head(r)==zs[1].full_sha256


def test_equal_payload_distinct_stride_preserved_and_decoded_budget_not_reduced():
    x=torch.arange(16,dtype=torch.float32).reshape(4,4).T;y=x.contiguous();h=TensorTreeHistory();h.append({'x':x,'alias':x,'dense':y});blob=h.pack()
    r=frozen(blob,decoded=128)
    t,stats=r.frame(0,payload_memo_bytes=64,return_stats=True)
    assert t['x'] is t['alias'] and t['x'] is not t['dense'] and t['x'].stride()==x.stride() and t['dense'].stride()==y.stride()
    assert stats['logical_work_bytes']==128 and stats['physical_payload_work_bytes']==64
    for cap in (0,64):
        with pytest.raises(ValueError,match='frame tensor decode budget'):frozen(blob,decoded=127).frame(0,payload_memo_bytes=cap)
