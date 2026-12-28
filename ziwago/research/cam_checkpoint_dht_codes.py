"""Experimental exact data-only native DHT SBC tuple code table envelope.

Only three authoritative native DHT checkpoint subtrees are transformed.
No live object mutation, graph re-encoding, role inference, or pickle loading.
"""
from __future__ import annotations
import torch
from .cam_checkpoint_frames import _episode_owner

_FORMAT="ziwago.research.dht-code-checkpoint.uint8.v1"
_REF="__cam_sbc_code_ref__"
_FIELDS=("episode_slot_codes","episodes_vsa","shard_buckets")
_MAX_CODES=262144
_MAX_REFS=1048576

def _owner(payload):
    ep=_episode_owner(payload);d=ep.get("vsa_dht")
    if (type(d) is not dict or d.get("__object__")!="ziwago.memory.hippocampus:SBCVSAShardedHippocampus"
        or type(d.get("attributes")) is not dict):raise ValueError("Missing canonical native DHT checkpoint owner")
    a=d["attributes"];n=a.get("n_blocks");bl=a.get("block_len")
    if type(n) is not int or not 8<=n<=256 or type(bl) is not int or not 1<=bl<=256 or any(k not in a for k in _FIELDS):
        raise ValueError("Bounded native UINT8 SBC checkpoint geometry")
    return a,n,bl

def _code(x,n,bl):
    if (type(x) is dict and set(x)=={"__sequence__","items"} and x["__sequence__"]=="tuple" and type(x["items"]) is list
        and len(x["items"])==n and all(type(v) is int and 0<=v<bl for v in x["items"])):
        return tuple(x["items"])
    return None

def pack_dht_checkpoint_payload(payload):
    from ziwago.organism.trainer_handoff import data_sha256
    if type(payload) is not dict or "schema_version" not in payload:raise ValueError("Fresh canonical native checkpoint export")
    owner,n,bl=_owner(payload);logical=data_sha256(payload);table=[];lookup={};refs=0
    def visit(x):
        nonlocal refs
        if type(x) is dict and _REF in x:raise ValueError("Reserved native SBC reference already present")
        code=_code(x,n,bl)
        if code is not None:
            i=lookup.get(code)
            if i is None:
                i=len(table);lookup[code]=i;table.append(code)
            refs+=1
            if len(table)>_MAX_CODES or refs>_MAX_REFS:raise ValueError("Bounded native SBC references")
            return {_REF:i}
        if type(x) is dict:return {k:visit(v) for k,v in x.items()}
        if type(x) is list:return [visit(v) for v in x]
        return x
    # Prepare without mutating until all three authoritative paths validate.
    packed={k:visit(owner[k]) for k in _FIELDS}
    if not table:raise ValueError("No actual native SBC code rows")
    data=torch.frombuffer(bytearray(v for code in table for v in code),dtype=torch.uint8)
    owner.update(packed)
    return dict(format=_FORMAT,payload=payload,logical_sha256=logical,code_storage=data,code_count=len(table),references=refs,n_blocks=n,block_len=bl)

def unpack_dht_checkpoint_payload(envelope):
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.organism.flat import _clone_checkpoint_containers
    if (type(envelope) is not dict or envelope.get("format")!=_FORMAT
        or set(envelope)!={"format","payload","logical_sha256","code_storage","code_count","references","n_blocks","block_len"}
        or type(envelope["payload"]) is not dict or type(envelope["logical_sha256"]) is not str or len(envelope["logical_sha256"])!=64):
        raise ValueError("Exact native DHT UINT8 envelope")
    payload=_clone_checkpoint_containers(envelope["payload"]);owner,n,bl=_owner(payload)
    count=envelope["code_count"];refs=envelope["references"];t=envelope["code_storage"]
    if (envelope["n_blocks"]!=n or envelope["block_len"]!=bl or type(count) is not int or not 1<=count<=_MAX_CODES
        or type(refs) is not int or not count<=refs<=_MAX_REFS or type(t) is not torch.Tensor or t.device.type!="cpu" or t.dtype!=torch.uint8
        or t.ndim!=1 or not t.is_contiguous() or t.storage_offset()!=0 or t.untyped_storage().nbytes()!=t.numel() or t.numel()!=count*n):
        raise ValueError("Exact native DHT table geometry")
    raw=t.numpy().tobytes()
    if any(v>=bl for v in raw):raise ValueError("SBC table index outside block")
    table=[raw[i*n:(i+1)*n] for i in range(count)]
    if len(set(table))!=count:raise ValueError("Nonunique native SBC code table")
    used=set();decoded=0
    def visit(x):
        nonlocal decoded
        if type(x) is dict and _REF in x:
            i=x[_REF]
            if set(x)!={_REF} or type(i) is not int or not 0<=i<count:raise ValueError("Invalid SBC code reference")
            decoded+=1
            if decoded>refs:raise ValueError("Unexpected SBC reference multiplicity")
            used.add(i)
            return {"__sequence__":"tuple","items":list(table[i])}
        if type(x) is dict:return {k:visit(v) for k,v in x.items()}
        if type(x) is list:return [visit(v) for v in x]
        return x
    for k in _FIELDS:owner[k]=visit(owner[k])
    if decoded!=refs or len(used)!=count or data_sha256(payload)!=envelope["logical_sha256"]:
        raise ValueError("Native SBC checkpoint logical digest mismatch")
    return payload
