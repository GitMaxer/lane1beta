import hashlib,json
import pytest,torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.tensor_tree_history import TensorTreeHistory,js
from tools.probes.deep_research.owner_archive.checkpoint_series import CheckpointSeries,HEADER as SERIES_HEADER
from tools.probes.deep_research.owner_archive.durable_owner_history import DurableOwnerHistoryReader,pack
from tools.probes.deep_research.owner_archive.streaming_owner_history import StreamingOwnerHistory,open_owner_archive
from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture


def test_exact_metadata_incremental_unicode_dedup_and_rollback():
    g=torch.Generator().manual_seed(74)
    t=TensorTreeHistory(compress_metadata=True,max_delta_depth=3)
    for i in range(24):
        x=torch.randint(0,12,(64,),generator=g,dtype=torch.int32)
        t.append({'unicode ё':('quoted\"',i,x,x), 'same':torch.zeros(128)})
        assert t.metadata_size==len(js(dict(records=list(t.records.values()),frames=t.frames)))
        assert t.encoded_payload_bytes==sum(map(len,t.payload.values()))
    blob=t.pack();before=(t.metadata_size,t.encoded_payload_bytes)
    t.max_metadata_bytes=t.metadata_size
    with pytest.raises(ValueError):t.append({'new':torch.ones(32)})
    assert t.pack()==blob and (t.metadata_size,t.encoded_payload_bytes)==before


def test_incremental_series_metadata_exact_resize_and_near_cap():
    s=CheckpointSeries(variable_delta=True,advanced_transforms=True)
    for i in range(10):
        s.append(bytes([i])*128+bytes(i))
        assert s.metadata_size==len(js(dict(max_depth=s.max_depth,records=s.records)))
        assert len(s.pack())==SERIES_HEADER.size+s.metadata_size+s.stored_bytes
    before=s.pack();s.max_series_bytes=len(before)
    with pytest.raises(ValueError):s.append(bytes(131))
    assert s.pack()==before


@pytest.mark.parametrize('split',[False,True])
def test_stream_full_first_explicit_modes_unchanged_native_and_near_cap(split,tmp_path):
    a=GenesisSynapse(12,20,USSynapseCfg(density=.3),seed=199);a.externally_clocked=True;a.learning_enabled=False
    before=data_sha256(export_runtime_tree(a));s=open_owner_archive(a,'p1-mode-contract',split=split,max_delta_depth=3,exact_receipt_each_append=False)
    xs=[]
    for i in range(16):
        zs=capture(a,s.scope);xs.append(zs);r=s.append(a)
        assert r['serialized_bytes_upper_bound']>=len(s.seal()[0])
        assert r['full_sha256']==data_sha256(export_runtime_tree(a))
        a.advance_time(.1,s_pre=torch.full((12,),i/31),decay_weights=False,plasticity_enabled=False)
    old=s.seal()[0];assert old==pack(xs,s.scope,split=split,max_delta_depth=3)
    reader=DurableOwnerHistoryReader(old,s.scope,hashlib.sha256(old).hexdigest())
    assert (reader.resource is not None)==split
    assert data_sha256(reader.frame(0))==before
    for cap in (len(old),len(old)-1):
        stream=StreamingOwnerHistory(s.scope,split=split,max_delta_depth=3,max_bytes=cap,exact_receipt_each_append=False)
        if cap==len(old):
            for z in xs:stream.append(z)
            assert stream.pack()==old
            with pytest.raises(ValueError):stream.append(xs[-1])
            assert stream.pack()==old
        else:
            with pytest.raises(ValueError):
                for z in xs:stream.append(z)
    foreign=GenesisSynapse(12,20,USSynapseCfg(density=.3),seed=199)
    with pytest.raises(ValueError):s.append(foreign)
    assert s.seal()[0]==old
    # Public opener has a full envelope by default, legacy constructors unchanged.
    if not split:
        default=open_owner_archive(a,'p1-default');default.append(a);b,scope,digest=default.seal()
        assert DurableOwnerHistoryReader(b,scope,digest).resource is None
        assert data_sha256(export_runtime_tree(a))==data_sha256(DurableOwnerHistoryReader(b,scope,digest).frame(0))


def test_publication_platform_refusal_before_any_write(monkeypatch,tmp_path):
    import os
    from tools.probes.deep_research.owner_archive.durable_owner_history import publish_atomic
    monkeypatch.delattr(os,'O_DIRECTORY',raising=False)
    b=b'isolated archive';p=tmp_path/'target'
    with pytest.raises(NotImplementedError):publish_atomic(p,b,hashlib.sha256(b).hexdigest())
    assert list(tmp_path.iterdir())==[]
