import torch,hashlib,pytest
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.tensor_tree_history import TensorTreeHistory,TensorTreeHistoryReader
def test_exact_alias_and_equal_value_distinction_across_frames():
    x=torch.tensor([1.,-0.,.5]);y=x.clone();a={"x":x,"alias":x,"distinct":y,2:[b"abc",torch.empty(0,dtype=torch.int64)]}
    h=TensorTreeHistory();h.append(a);b={"x":x.clone(),"other":torch.ones(3)};h.append(b)
    blob=h.pack();digest=hashlib.sha256(blob).hexdigest();r=TensorTreeHistoryReader(blob,digest)
    z=r.frame(0);assert data_sha256(z)==data_sha256(a) and z["x"] is z["alias"] and z["x"] is not z["distinct"]
    assert data_sha256(r.frame(1))==data_sha256(b)
    assert len(h.records)==3
    with pytest.raises(ValueError):TensorTreeHistoryReader(blob+b"x",digest)
    with pytest.raises(ValueError):TensorTreeHistoryReader(blob,digest,max_decoded_bytes=1)

def test_compressed_metadata_exact_and_bounded():
    from tools.probes.deep_research.owner_archive.tensor_tree_history import MAGIC_Z
    h=TensorTreeHistory(compress_metadata=True);tree={f"long_repeated_metadata_key_{i}":[1,2,3,"repeated"] for i in range(100)}
    h.append(tree);blob=h.pack();digest=hashlib.sha256(blob).hexdigest();assert blob[:8]==MAGIC_Z
    r=TensorTreeHistoryReader(blob,digest);assert r.frame(0)==tree
    with pytest.raises(ValueError):TensorTreeHistoryReader(blob,digest,max_metadata_bytes=10)

def test_preserve_nonoverlapping_transpose_stride_and_refuse_offset():
    x=torch.arange(12,dtype=torch.float32).reshape(3,4).T;y=x.contiguous()
    h=TensorTreeHistory(compress_metadata=True);h.append({"transposed":x,"dense":y})
    b=h.pack();r=TensorTreeHistoryReader(b,hashlib.sha256(b).hexdigest()).frame(0)
    assert torch.equal(r["transposed"],x) and r["transposed"].stride()==x.stride()
    assert r["dense"].stride()==y.stride() and r["transposed"] is not r["dense"]
    assert len(h.records)==1
    with pytest.raises(ValueError):h.append({"offset":torch.arange(10)[1:]})

def test_distinct_shared_storage_views_refused_atomically():
    h=TensorTreeHistory(compress_metadata=True);x=torch.arange(12).reshape(3,4)
    h.append({"x":x.clone()});old=h.pack()
    with pytest.raises(ValueError,match="share storage"):
        h.append({"x":x,"transposed_view":x.T})
    assert h.pack()==old
    h.append({"x":x,"alias":x});assert len(h.frames)==2

def test_bounded_tree_structure_and_malformed_schema():
    h=TensorTreeHistory(max_tree_depth=2,max_nodes=5,max_records=1)
    h.append({"a":torch.ones(1)});before=h.pack()
    with pytest.raises(ValueError):h.append([[[[1]]]])
    with pytest.raises(ValueError):h.append(list(range(10)))
    with pytest.raises(ValueError):h.append({"new":torch.zeros(1)})
    assert h.pack()==before
    b=h.pack();d=hashlib.sha256(b).hexdigest()
    with pytest.raises(ValueError):TensorTreeHistoryReader(b,d,max_nodes=1).frame(0)
    h2=TensorTreeHistory();h2.append([[[[1]]]]);b2=h2.pack()
    with pytest.raises(ValueError):TensorTreeHistoryReader(b2,hashlib.sha256(b2).hexdigest(),max_tree_depth=2).frame(0)
    cyc=[];cyc.append(cyc)
    with pytest.raises(ValueError):h2.append(cyc)

def test_conservative_metadata_budget_does_not_change_archive_acceptance():
    h=TensorTreeHistory(compress_metadata=True);x={"same_metadata_key_"+str(i):[1,2,"same"] for i in range(100)};h.append(x);b=h.pack()
    q=TensorTreeHistory(compress_metadata=True,conservative_metadata_budget=True,max_bytes=len(b));q.append(x)
    assert q.pack()==b
    with pytest.raises(ValueError):q.append({"other":"x"*10000})
    assert q.pack()==b
