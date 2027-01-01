import json,zlib,hashlib
from dataclasses import FrozenInstanceError
import pytest,torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.owner_source_identity import runtime_source_sha256
from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture
from tools.probes.deep_research.owner_archive import durable_owner_history as d
from tools.probes.deep_research.owner_archive.prepared_owner_archive import PreparedOwnerArchive
from tools.probes.deep_research.owner_archive import owner_restore_contract as guard

S='a'*64

def owner(density=.3,seed=7):
    s=GenesisSynapse(8,16,USSynapseCfg(density=density),seed=seed);s.externally_clocked=True;s.learning_enabled=False;return s

def head(s):return data_sha256(export_runtime_tree(s))
def state(s):return head(s),vars(s),s.mask,s.cfg

def unchanged(s,old):assert head(s)==old[0] and vars(s) is old[1] and s.mask is old[2] and s.cfg is old[3]

def advance(s,i=1):s.advance_time(.1,s_pre=torch.full((8,),i*.12),decay_weights=False,plasticity_enabled=False)
def archive(split=True):
    s=owner();x=torch.arange(16,dtype=torch.float32).reshape(4,4).T;s.slot=x;s.alias=x;s.distinct=x.clone();zs=[]
    for i in (1,2,3):advance(s,i);zs.append(capture(s,S))
    b=d.pack(zs,S,split=split,max_delta_depth=3);return b,d.sha(b),zs

def bind(s,digest,index,cap=64*1024*1024):return guard.bind_owner_restore(s,expected_head_sha256=head(s),scope=S,artifact_sha256=digest,expected_runtime_source_sha256=runtime_source_sha256(),frame_index=index,max_owner_bytes=cap)


@pytest.mark.parametrize('split',[False,True])
def test_frozen_metadata_and_exact_fresh_alias_slots(split):
    blob,digest,zs=archive(split);p=PreparedOwnerArchive(blob,S,digest);r=d.DurableOwnerHistoryReader(blob,S,digest)
    assert p.serialized_bytes==len(blob) and 0<p.raw_index_bytes and 0<p.index_nodes and p.tensor.max_decode_work_bytes==r.tensor.max_decode_work_bytes
    with pytest.raises(FrozenInstanceError):p.archive_sha256='0'*64
    with pytest.raises(FrozenInstanceError):p.tensor.blob=b'new'
    with pytest.raises(TypeError):p.frames[0]['full_sha256']='0'*64
    key=next(iter(p.tensor.records));with_record=p.tensor.records[key][0]
    with pytest.raises(TypeError):with_record['codec']='raw'
    assert isinstance(with_record['shape'],tuple)
    with pytest.raises(TypeError):p.tensor.frames[0]['tree'][0]='p'
    for j in (2,0,1,0):
        x=p.frame(j);y=r.frame(j);assert data_sha256(x)==data_sha256(y)==zs[j].full_sha256
        assert guard.tensor_layout_sha256(x)==guard.tensor_layout_sha256(y)
        a=x['attributes'];assert a['slot'] is a['alias'] and a['slot'] is not a['distinct'] and a['slot'].stride()==(1,4)
        a['slot'].zero_();assert not torch.equal(a['slot'],a['distinct'])
        assert data_sha256(p.frame(j))==zs[j].full_sha256


def test_raw_index_limits_and_lazy_logical_decode_budget():
    b,h,_=archive(False);p=PreparedOwnerArchive(b,S,h)
    with pytest.raises(ValueError,match='aggregate raw metadata'):PreparedOwnerArchive(b,S,h,max_index_bytes=p.raw_index_bytes-1)
    with pytest.raises(ValueError,match='structure budget'):PreparedOwnerArchive(b,S,h,max_index_nodes=p.index_nodes-1)
    q=PreparedOwnerArchive(b,S,h,max_index_bytes=p.raw_index_bytes,max_index_nodes=p.index_nodes)
    assert q.raw_index_bytes==p.raw_index_bytes and q.index_nodes==p.index_nodes
    for cls in (d.DurableOwnerHistoryReader,PreparedOwnerArchive):
        with pytest.raises(ValueError,match='budget|payload'):cls(b,S,h,max_decoded_bytes=512).frame(0)


def test_rehashed_envelope_with_corrupt_tensor_payload_is_still_refused():
    s=owner();advance(s);z=capture(s,S);b=d.pack([z],S,split=False)
    magic,n,raw_n,t,r=d.HEADER.unpack_from(b);pos=d.HEADER.size+n
    manifest=json.loads(zlib.decompress(b[d.HEADER.size:pos]));tensor=bytearray(b[pos:pos+t]);tensor[-1]^=1;tensor=bytes(tensor)
    manifest['tensor_sha256']=d.sha(tensor);raw=d.json_bytes(manifest);compressed=zlib.compress(raw)
    bad=d.HEADER.pack(magic,len(compressed),len(raw),len(tensor),0)+compressed+tensor;digest=d.sha(bad)
    prepared=PreparedOwnerArchive(bad,S,digest);one=d.DurableOwnerHistoryReader(bad,S,digest)
    for reader in (one,prepared):
        with pytest.raises(ValueError):reader.frame(0)
    with pytest.raises(ValueError):prepared.frame(0,payload_memo_bytes=256*1024)
    receiver=owner();old=state(receiver);intent=bind(receiver,digest,0)
    with pytest.raises(ValueError):guard.restore_prepared_archive_into(receiver,prepared,0,binding=intent)
    unchanged(receiver,old);assert not intent.consumed


def test_prepared_scope_digest_index_stale_receiver_budget_and_consumption():
    b,h,zs=archive();p=PreparedOwnerArchive(b,S,h);r=owner();old=state(r);intent=bind(r,h,1)
    with pytest.raises(ValueError):PreparedOwnerArchive(b,S,'0'*64)
    with pytest.raises(ValueError):PreparedOwnerArchive(b,'b'*64,h)
    with pytest.raises(ValueError):guard.restore_prepared_archive_into(r,p,0,binding=intent)
    unchanged(r,old)
    other=owner();old_other=state(other)
    with pytest.raises(ValueError):guard.restore_prepared_archive_into(other,p,1,binding=intent)
    unchanged(other,old_other)
    with pytest.raises(ValueError,match='budget mismatch'):guard.restore_prepared_archive_into(r,p,1,binding=bind(r,h,1,cap=1024*1024))
    unchanged(r,old)
    advance(r,2);old=state(r)
    with pytest.raises(ValueError,match='stale'):guard.restore_prepared_archive_into(r,p,1,binding=intent)
    unchanged(r,old)
    intent=bind(r,h,1);guard.restore_prepared_archive_into(r,p,1,binding=intent);assert head(r)==zs[1].full_sha256
    old=state(r)
    with pytest.raises(ValueError,match='consumed'):guard.restore_prepared_archive_into(r,p,1,binding=intent)
    unchanged(r,old)


@pytest.mark.parametrize('phase',['stage','commit'])
def test_prepared_rollback_and_retry(phase,monkeypatch):
    b,h,zs=archive();p=PreparedOwnerArchive(b,S,h);r=owner();old=state(r);intent=bind(r,h,1)
    if phase=='stage':
        native=guard.load_runtime_tree
        def fail(o,*args,**kw):
            assert o is None;s=native(o,*args,**kw);s.u_syn.zero_();raise RuntimeError('test stage failure')
        monkeypatch.setattr(guard,'load_runtime_tree',fail)
    else:
        native=guard._snapshot
        def fail(o,*args,**kw):
            if o is r and vars(o) is not old[1]:raise RuntimeError('test commit failure')
            return native(o,*args,**kw)
        monkeypatch.setattr(guard,'_snapshot',fail)
    with pytest.raises(RuntimeError,match='test'):guard.restore_prepared_archive_into(r,p,1,binding=intent)
    unchanged(r,old);assert not intent.consumed
    monkeypatch.undo();guard.restore_prepared_archive_into(r,p,1,binding=intent);assert intent.consumed and head(r)==zs[1].full_sha256
