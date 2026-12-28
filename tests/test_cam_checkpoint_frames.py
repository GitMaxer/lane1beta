"""Experimental native checkpoint envelope must not bypass ordinary loader."""
import copy
import torch
import pytest

from ziwago.research.cam_checkpoint_frames import (pack_checkpoint_payload,unpack_checkpoint_payload,
    is_frame_checkpoint,_PATH)
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_native_phase31 import run


def payload(bank):
    p={"schema_version":"test"}
    node=p
    for key in _PATH:
        node[key]={}
        node=node[key]
    node["episodes"]=bank
    return p,node


def test_frame_checkpoint_envelope_exact_detach_no_duplicate():
    p,owner=payload([{"__sequence__":"tuple","items":[torch.tensor([0.,-0.,1.]),3]}])
    digest=data_sha256(p);envelope=pack_checkpoint_payload(p)
    assert is_frame_checkpoint(envelope) and owner["episodes"] is None
    rebuilt=unpack_checkpoint_payload(envelope)
    assert data_sha256(rebuilt)==digest
    assert envelope["payload"] is p and owner["episodes"] is None
    broken=copy.deepcopy(envelope);broken["logical_sha256"]="0"*64
    with pytest.raises(ValueError,match="logical digest"):unpack_checkpoint_payload(broken)
    broken=copy.deepcopy(envelope)
    node=broken["payload"]
    for key in _PATH:node=node[key]
    node["episodes"]=[]
    with pytest.raises(ValueError,match="Duplicate"):unpack_checkpoint_payload(broken)


@pytest.mark.parametrize("kind",["internal","external","view","container","bank"])
def test_frame_checkpoint_aliases_fail_before_detaching(kind):
    t=torch.ones(8);bank=[(t,)]
    if kind=="internal":bank.append((t,))
    if kind=="view":bank=[(t[::2],)]
    if kind=="container":
        v=[t];bank=[v,v]
    p,owner=payload(bank)
    if kind=="external":p["ref"]=t
    if kind=="bank":p["ref"]=bank
    with pytest.raises(ValueError,match="alias|authoritative|contiguous"):
        pack_checkpoint_payload(p)
    assert owner["episodes"] is bank


def test_legacy_nonstring_format_metadata_not_frame_checkpoint():
    assert not is_frame_checkpoint({"format":torch.ones(2)})
    assert not is_frame_checkpoint({"format":["research"]})


def test_actual_native_checkpoint_frame_roundtrip():
    r=run(17)
    assert r["packed_file_bytes"]<r["native_file_bytes"]
    assert r["ordinary"]["normalized_runtime_sha256"]==r["framed"]["normalized_runtime_sha256"]
    assert r["ordinary"]["native"]==r["framed"]["native"]
    assert {x["label"] for x in r["rejected"]}=={"no_optin","missing_sha","wrong_sha","mmap","logical_tampering"}
