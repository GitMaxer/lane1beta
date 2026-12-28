"""Lossless native uint8 checkpoint carrier adjudication."""
import copy
import pytest
import torch
from ziwago.research.cam_checkpoint_frames import pack_checkpoint_payload,unpack_checkpoint_payload,is_frame_checkpoint
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.cam_checkpoint_frames import _PATH

def payload(bank):
    p={"schema_version":"test"};node=p
    for key in _PATH:node[key]={};node=node[key]
    node["episodes"]=bank
    return p,node
from tools.probes.cam_native_phase50 import run

def test_byte_storage_compatibility():
    bank=[(torch.tensor([0.,-0.,1.]),3),(torch.arange(128,dtype=torch.uint8),True)]
    old,_=payload(copy.deepcopy(bank));new,owner=payload(copy.deepcopy(bank))
    digest=data_sha256(new);legacy=pack_checkpoint_payload(old)
    u=pack_checkpoint_payload(new,storage_format="uint8")
    assert owner["episodes"] is None and is_frame_checkpoint(u) and is_frame_checkpoint(legacy)
    assert u["frame_lengths"]==tuple(map(len,legacy["frames"]))
    assert u["frame_storage"].numpy().tobytes()==b"".join(legacy["frames"])
    assert data_sha256(unpack_checkpoint_payload(legacy))==data_sha256(unpack_checkpoint_payload(u))==digest
    assert u["frame_storage"].untyped_storage().nbytes()==u["frame_storage"].numel()

@pytest.mark.parametrize("kind",["dtype","length","negative","bool_length","empty","list","extra","offset","shape","content","format"])
def test_uint8_malformed_reject(kind):
    p,_=payload([(torch.arange(32,dtype=torch.float32),)])
    u=pack_checkpoint_payload(p,storage_format="uint8")
    x=u["frame_storage"];n=u["frame_lengths"][0]
    if kind=="dtype":u["frame_storage"]=x.float()
    if kind=="length":u["frame_lengths"]=(n+1,)
    if kind=="negative":u["frame_lengths"]=(-n,)
    if kind=="bool_length":u["frame_lengths"]=(True,)
    if kind=="empty":u["frame_lengths"]=()
    if kind=="list":u["frame_lengths"]=[n]
    if kind=="extra":u["frame_storage"]=torch.cat((x,torch.zeros(1,dtype=torch.uint8)))[:-1]
    if kind=="offset":u["frame_storage"]=torch.cat((torch.zeros(1,dtype=torch.uint8),x))[1:]
    if kind=="shape":u["frame_storage"]=x.reshape(1,-1)
    if kind=="content":x[12]^=1
    if kind=="format":u["format"]=torch.ones(2)
    with pytest.raises((ValueError,RuntimeError)):unpack_checkpoint_payload(u)

def test_unsupported_format_preserves_source():
    bank=[(torch.ones(3),)]
    p,owner=payload(bank)
    with pytest.raises(ValueError):pack_checkpoint_payload(p,storage_format="bad")
    assert owner["episodes"] is bank

def test_actual_native_uint8_checkpoint():
    r=run(181,8)
    assert r["exact_carrier_bytes"] and r["packed_file_bytes"]<r["legacy_file_bytes"]<r["native_file_bytes"]
    assert all(r["ordinary"][k]==r["legacy"][k]==r["framed"][k] for k in ("native","validation","normalized_runtime_sha256"))
    assert len(r["rejected"])==9
