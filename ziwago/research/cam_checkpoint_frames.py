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
_PATH=("core_runtime_state","core","life","attributes","hippo","attributes","episodic","attributes")
_KEYS={"format","payload","frames","logical_sha256","episode_sha256"}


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


def pack_checkpoint_payload(payload):
    """Consumes only a newly exported validated checkpoint payload, not a live owner."""
    from ziwago.organism.trainer_handoff import data_sha256
    if type(payload) is not dict or "schema_version" not in payload:raise ValueError("Native checkpoint payload required")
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
    owner["episodes"]=None
    return dict(format=_FORMAT,payload=payload,frames=frames,logical_sha256=logical_sha,episode_sha256=episode_sha)


def unpack_checkpoint_payload(envelope):
    """Materialize exact canonical checkpoint, then caller runs ordinary validation."""
    from ziwago.organism.flat import _clone_checkpoint_containers
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(envelope) is not dict or set(envelope)!=_KEYS or envelope["format"]!=_FORMAT
        or type(envelope["payload"]) is not dict or type(envelope["frames"]) is not tuple
        or type(envelope["logical_sha256"]) is not str or len(envelope["logical_sha256"])!=64):
        raise ValueError("Invalid native frame checkpoint envelope")
    frames=envelope["frames"]
    _validate_frames(frames,envelope["episode_sha256"])
    payload=_clone_checkpoint_containers(envelope["payload"])
    owner=_episode_owner(payload)
    if owner["episodes"] is not None:raise ValueError("Duplicate authoritative native episode data")
    owner["episodes"]=[open_frame(f) for f in frames]
    if data_sha256(payload)!=envelope["logical_sha256"]:
        raise ValueError("Reconstructed native checkpoint logical digest mismatch")
    return payload


def is_frame_checkpoint(value):
    return type(value) is dict and type(value.get("format")) is str and value["format"]==_FORMAT
