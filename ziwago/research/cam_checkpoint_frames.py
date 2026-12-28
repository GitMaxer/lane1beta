"""Opt-in native checkpoint envelope packing only authoritative episode rows.

All other native state remains the existing weights-only torch checkpoint.
A verified externally supplied archive SHA is required before loading this
research envelope; original checkpoint logical digest is checked after decode.
"""
from __future__ import annotations

import torch

from .cam_episode_frames import (_MAX_BANK,_MAX_RECORDS,_frame_raw_size,
                                 seal_frame,open_frame,_validate_frames)

_FORMAT="ziwago.research.episode-frames-checkpoint.v1"
_UINT8_FORMAT="ziwago.research.episode-frames-checkpoint.uint8.v1"
_PATH=("core_runtime_state","core","life","attributes","hippo","attributes","episodic","attributes")
_KEYS={"format","payload","frames","logical_sha256","episode_sha256"}
_UINT8_KEYS={"format","payload","frame_storage","frame_lengths","logical_sha256","episode_sha256"}


def _episode_owner(payload):
    value=payload
    try:
        for key in _PATH:
            if type(value) is not dict:raise KeyError(key)
            value=value[key]
        if type(value) is not dict or "episodes" not in value:raise KeyError("episodes")
    except KeyError as exc:raise ValueError("Missing canonical native episode checkpoint path") from exc
    return value


def _walk(value,skip=None,seen=None):
    if value is skip:return
    if isinstance(value,torch.Tensor):yield value
    elif type(value) in (dict,list,tuple):
        if seen is not None:
            if id(value) in seen:return
            seen.add(id(value))
        for child in (value.values() if type(value) is dict else value):
            yield from _walk(child,skip,seen)


def _storage_key(t):
    return (t.device.type,t.device.index,t.untyped_storage().data_ptr())


def _check_aliases(payload,bank):
    # The frame format stores logical contiguous bytes, not shared-storage
    # graphs. Refuse aliases/layout that could change native checkpoint behavior.
    def mutable_containers(x):
        if type(x) in (dict,list,tuple):
            if type(x) in (dict,list):yield id(x)
            for v in x.values() if type(x) is dict else x:
                yield from mutable_containers(v)
    identifiers=list(mutable_containers(bank));owned=set(identifiers)
    if len(owned)!=len(identifiers):
        raise ValueError("Episode checkpoint mutable container alias inside bank")
    # Walk the full exported payload, stopping on each encounter of the
    # episode bank; reject any second reference and nested alias elsewhere.
    found=0;seen=set()
    def outside(x):
        nonlocal found
        if x is bank:found+=1;return
        if type(x) in (dict,list,tuple):
            if id(x) in owned:raise ValueError("Episode checkpoint container alias outside bank")
            if id(x) in seen:return
            seen.add(id(x))
            for v in x.values() if type(x) is dict else x:outside(v)
    outside(payload)
    if found!=1:raise ValueError("Episode checkpoint bank must have one authoritative reference")
    keys=set()
    for t in _walk(bank):
        if (type(t) is not torch.Tensor or t.layout!=torch.strided or
            not t.is_contiguous() or t.storage_offset()!=0 or
            t.untyped_storage().nbytes()!=t.numel()*t.element_size()):
            raise ValueError("Episode checkpoint frame requires independent contiguous tensor storage")
        if t.numel():
            key=_storage_key(t)
            if key in keys:raise ValueError("Episode checkpoint tensor alias inside bank")
            keys.add(key)
    if any(t.numel() and _storage_key(t) in keys for t in _walk(payload,skip=bank,seen=set())):
        raise ValueError("Episode checkpoint tensor alias outside bank")


def pack_checkpoint_payload(payload,*,storage_format="bytes"):
    """Consumes only a newly exported validated checkpoint payload, not a live owner."""
    from ziwago.organism.trainer_handoff import data_sha256
    if storage_format not in ("bytes","uint8") or type(payload) is not dict or "schema_version" not in payload:
        raise ValueError("Native checkpoint payload and explicit storage format required")
    owner=_episode_owner(payload);bank=owner["episodes"]
    if type(bank) is not list or not 1<=len(bank)<=_MAX_RECORDS:
        raise ValueError("Bounded nonempty native episode checkpoint bank required")
    _check_aliases(payload,bank)
    logical_sha=data_sha256(payload);episode_sha=data_sha256(bank)
    frames=[];raw_total=encoded_total=0
    for row in bank:
        frame=seal_frame(row)
        raw_total+=_frame_raw_size(frame);encoded_total+=len(frame)
        if raw_total>_MAX_BANK or encoded_total>_MAX_BANK:raise ValueError("Checkpoint frame bank budget")
        frames.append(frame)
    frames=tuple(frames)
    _validate_frames(frames,episode_sha)
    if storage_format=="bytes":
        owner["episodes"]=None
        return dict(format=_FORMAT,payload=payload,frames=frames,logical_sha256=logical_sha,episode_sha256=episode_sha)
    # Native data storage avoids pickle protocol-2 expansion of opaque bytes.
    lengths=tuple(len(frame) for frame in frames)
    storage=torch.frombuffer(bytearray(b"".join(frames)),dtype=torch.uint8)
    owner["episodes"]=None
    return dict(format=_UINT8_FORMAT,payload=payload,frame_storage=storage,frame_lengths=lengths,
                logical_sha256=logical_sha,episode_sha256=episode_sha)


def unpack_checkpoint_payload(envelope):
    """Materialize exact canonical checkpoint, then caller runs ordinary validation."""
    from ziwago.organism.flat import _clone_checkpoint_containers
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(envelope) is not dict or type(envelope.get("format")) is not str or envelope.get("format") not in (_FORMAT,_UINT8_FORMAT)
        or type(envelope.get("payload")) is not dict or type(envelope.get("logical_sha256")) is not str
        or len(envelope["logical_sha256"])!=64):
        raise ValueError("Invalid native frame checkpoint envelope")
    if envelope["format"]==_FORMAT:
        if set(envelope)!=_KEYS or type(envelope["frames"]) is not tuple:
            raise ValueError("Invalid native bytes frame envelope")
        frames=envelope["frames"]
    else:
        if set(envelope)!=_UINT8_KEYS:raise ValueError("Invalid native uint8 frame envelope")
        lengths=envelope["frame_lengths"];storage=envelope["frame_storage"]
        if (type(lengths) is not tuple or not 1<=len(lengths)<=_MAX_RECORDS
            or any(type(n) is not int or not 6<=n<=_MAX_BANK for n in lengths) or sum(lengths)>_MAX_BANK
            or type(storage) is not torch.Tensor or storage.layout!=torch.strided or storage.device.type!="cpu"
            or storage.dtype!=torch.uint8 or storage.ndim!=1 or storage.storage_offset()!=0 or not storage.is_contiguous()
            or storage.numel()!=sum(lengths) or storage.untyped_storage().nbytes()!=storage.numel()):
            raise ValueError("Invalid bounded native uint8 storage extent")
        raw=storage.numpy().tobytes();start=0;rows=[]
        for n in lengths:rows.append(raw[start:start+n]);start+=n
        frames=tuple(rows)
    _validate_frames(frames,envelope["episode_sha256"])
    payload=_clone_checkpoint_containers(envelope["payload"])
    owner=_episode_owner(payload)
    if owner["episodes"] is not None:raise ValueError("Duplicate authoritative native episode data")
    owner["episodes"]=[open_frame(f) for f in frames]
    if data_sha256(payload)!=envelope["logical_sha256"]:
        raise ValueError("Reconstructed native checkpoint logical digest mismatch")
    return payload


def is_frame_checkpoint(value):
    return type(value) is dict and type(value.get("format")) is str and value["format"] in (_FORMAT,_UINT8_FORMAT)
