"""Experimental, bounded non-executable episode frames (not a checkpoint format).

Explicit little-endian v1 typed scalar/tree/tensor payload, per-row lossless
compression and an archive checksum. A portable archive is admitted only onto
the exact same native bank, with independently supplied logical SHA256.
"""
from __future__ import annotations

import gc
import hashlib
import math
import struct
import sys
import weakref
import zlib
from pathlib import Path

import torch

from .cam_packed_episode import (PackedEpisodeBank, _DTYPES, _walk,
                                 _tree_shallow_bytes, _MAX_TENSOR_BYTES,
                                 unpack_packed_bank)

_MAGIC=b"ZEPF\x01"
_MAX_ROW=16*1024*1024
_MAX_BANK=64*1024*1024
_MAX_NODES=65536
_MAX_RECORDS=256
_TYPES=tuple(_DTYPES.values())


def _little_endian():
    if sys.byteorder!="little":
        raise ValueError("Episode frame v1 currently requires a little-endian host")


def _u32(n):
    return struct.pack("<I",n)


def _encode_row(row):
    _little_endian()
    out=bytearray()
    nodes=0
    def put(s):
        if len(out)+len(s)>_MAX_ROW:
            raise ValueError("Episode frame exceeds raw row budget")
        out.extend(s)
    def blob(b):
        put(_u32(len(b)));put(b)
    def visit(x,depth):
        nonlocal nodes
        nodes+=1
        if depth>20 or nodes>_MAX_NODES:raise ValueError("Episode frame tree bound")
        if x is None:put(b"n")
        elif type(x) is bool:put(b"T" if x else b"F")
        elif type(x) is int:
            if not -(1<<63)<=x<(1<<63):raise ValueError("Episode frame integer bound")
            put(b"i"+struct.pack("<q",x))
        elif type(x) is float:put(b"f"+struct.pack("<d",x))
        elif type(x) is str:put(b"s");blob(x.encode("utf-8"))
        elif type(x) is bytes:put(b"b");blob(x)
        elif type(x) is dict:
            if len(x)>_MAX_NODES//2:raise ValueError("Episode frame map bound")
            put(b"d"+_u32(len(x)))
            for key,v in x.items():
                if type(key) not in (str,int):raise ValueError("Episode frame native map key required")
                visit(key,depth+1);visit(v,depth+1)
        elif type(x) in (tuple,list):
            if len(x)>_MAX_NODES:raise ValueError("Episode frame sequence bound")
            put((b"t" if type(x) is tuple else b"l")+_u32(len(x)))
            for v in x:visit(v,depth+1)
        elif type(x) is torch.Tensor:
            if (x.layout!=torch.strided or x.device.type!="cpu" or x.requires_grad
                or x.dtype not in _TYPES or x.ndim>16 or any(i>_MAX_TENSOR_BYTES for i in x.shape)
                or math.prod(max(1,n) for n in x.shape)>_MAX_TENSOR_BYTES
                or x.numel()*x.element_size()>_MAX_TENSOR_BYTES):
                raise ValueError("Bounded native CPU tensor required")
            put(b"x"+bytes((_TYPES.index(x.dtype),x.ndim)))
            for n in x.shape:put(_u32(n))
            raw=x.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            put(raw)
        else:raise ValueError("Unsupported episode frame value")
    visit(row,0)
    return bytes(out)


class _Reader:
    def __init__(self,data):
        self.data=data;self.pos=0;self.nodes=0
    def take(self,n):
        if type(n) is not int or n<0 or n>len(self.data)-self.pos:raise ValueError("Truncated episode frame")
        x=self.data[self.pos:self.pos+n];self.pos+=n;return x
    def u32(self):return struct.unpack("<I",self.take(4))[0]
    def finish(self):
        if self.pos!=len(self.data):raise ValueError("Trailing episode frame bytes")
    def value(self,depth=0):
        self.nodes+=1
        if depth>20 or self.nodes>_MAX_NODES:raise ValueError("Episode frame tree bound")
        tag=self.take(1)
        if tag==b"n":return None
        if tag==b"T":return True
        if tag==b"F":return False
        if tag==b"i":return struct.unpack("<q",self.take(8))[0]
        if tag==b"f":return struct.unpack("<d",self.take(8))[0]
        if tag in (b"s",b"b"):
            payload=self.take(self.u32())
            return payload.decode("utf-8") if tag==b"s" else payload
        if tag in (b"t",b"l",b"d"):
            n=self.u32()
            if n*(2 if tag==b"d" else 1)>_MAX_NODES-self.nodes:raise ValueError("Episode frame container bound")
            if tag==b"d":
                obj={}
                for _ in range(n):
                    k=self.value(depth+1)
                    if type(k) not in (str,int) or k in obj:raise ValueError("Invalid/duplicate episode map key")
                    obj[k]=self.value(depth+1)
                return obj
            obj=[self.value(depth+1) for _ in range(n)]
            return tuple(obj) if tag==b"t" else obj
        if tag==b"x":
            dtype,rank=self.take(2)
            if dtype>=len(_TYPES) or rank>16:raise ValueError("Invalid episode tensor dtype/rank")
            shape=tuple(self.u32() for _ in range(rank))
            # Bound dimensions even with zero-element arrays (reject enormous
            # zero-width shape products whose strides can overflow).
            if any(n>_MAX_TENSOR_BYTES for n in shape) or math.prod(max(1,n) for n in shape)>_MAX_TENSOR_BYTES:
                raise ValueError("Episode tensor shape bound")
            dt=_TYPES[dtype];size=math.prod(shape)*torch.empty((),dtype=dt).element_size()
            if size>_MAX_TENSOR_BYTES:raise ValueError("Episode tensor byte bound")
            raw=self.take(size)
            if not raw:return torch.empty(shape,dtype=dt)
            return torch.frombuffer(bytearray(raw),dtype=dt).reshape(shape)
        raise ValueError("Unknown episode frame tag")


def seal_frame(row):
    raw=_encode_row(row)
    compressed=zlib.compress(raw,6)
    codec,payload=min(((b"r",raw),(b"z",compressed)),key=lambda p:len(p[1]))
    return codec+_u32(len(raw))+payload


def _frame_raw_size(frame):
    if type(frame) is not bytes or not 5<len(frame)<=_MAX_ROW+5 or frame[:1] not in (b"r",b"z"):
        raise ValueError("Invalid episode frame")
    n=struct.unpack("<I",frame[1:5])[0]
    if not 0<n<=_MAX_ROW:raise ValueError("Episode frame raw size bound")
    return n


def open_frame(frame):
    _little_endian()
    n=_frame_raw_size(frame)
    if frame[:1]==b"r":raw=frame[5:]
    else:
        d=zlib.decompressobj()
        try:raw=d.decompress(frame[5:],n+1)
        except zlib.error as exc:raise ValueError("Invalid zlib episode frame") from exc
        if not d.eof or d.unconsumed_tail or d.unused_data:raise ValueError("Invalid bounded zlib episode frame")
    if len(raw)!=n:raise ValueError("Episode frame raw length mismatch")
    reader=_Reader(raw);value=reader.value();reader.finish();return value


def _validate_frames(frames,expected_sha256):
    from ziwago.organism.trainer_handoff import data_sha256
    if type(expected_sha256) is not str or len(expected_sha256)!=64:
        raise ValueError("Expected logical SHA256 required")
    try:digest=bytes.fromhex(expected_sha256)
    except ValueError as exc:raise ValueError("Expected logical SHA256 required") from exc
    if len(digest)!=32 or not 1<=len(frames)<=_MAX_RECORDS or sum(map(_frame_raw_size,frames))>_MAX_BANK:
        raise ValueError("Episode archive bank bounds")
    if sum(map(len,frames))>_MAX_BANK:raise ValueError("Episode archive encoded size bound")
    if data_sha256([open_frame(f) for f in frames])!=expected_sha256:
        raise ValueError("Episode archive logical digest mismatch")
    return digest


def write_archive(path,bank,*,expected_sha256):
    if type(bank) is not PackedEpisodeBank or not all(type(f) is bytes for f in bank._packed):
        raise ValueError("Frame-backed packed owner required")
    frames=bank._packed
    digest=_validate_frames(frames,expected_sha256)
    body=_MAGIC+digest+struct.pack("<H",len(frames))+b"".join(_u32(len(f))+f for f in frames)
    archive=body+hashlib.sha256(body).digest()
    with Path(path).open("xb") as f:f.write(archive)
    return len(archive)


def read_archive(path,*,expected_sha256):
    """Checksum integrity is not authentication: independent logical digest required."""
    _little_endian()
    with Path(path).open("rb") as f:raw=f.read(_MAX_BANK+2048+1)
    if len(raw)>_MAX_BANK+2048 or len(raw)<len(_MAGIC)+66:
        raise ValueError("Episode archive file bounds")
    body,checksum=raw[:-32],raw[-32:]
    if hashlib.sha256(body).digest()!=checksum:raise ValueError("Episode archive checksum mismatch")
    r=_Reader(body)
    if r.take(len(_MAGIC))!=_MAGIC:raise ValueError("Episode archive magic/version mismatch")
    if r.take(32).hex()!=expected_sha256:raise ValueError("Independent episode archive identity mismatch")
    n=struct.unpack("<H",r.take(2))[0]
    if not 1<=n<=_MAX_RECORDS:raise ValueError("Episode archive record count bound")
    frames=tuple(r.take(r.u32()) for _ in range(n));r.finish()
    _validate_frames(frames,expected_sha256)
    return frames


def install_frame_bank(owner,*,expected_sha256,archive_path=None,disposable=False):
    """Replace exact matching dense owner only. Cannot import foreign episodes."""
    from ziwago.memory.hippocampus import Hippocampus
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(owner) is not Hippocampus or disposable is not True or type(owner.episodes) is not list
        or not 1<=len(owner.episodes)<=_MAX_RECORDS or data_sha256(owner.episodes)!=expected_sha256):
        raise ValueError("Exact bounded disposable dense bank required")
    old=owner.episodes
    refs={id(t):weakref.ref(t) for t in _walk(old) if type(t) is torch.Tensor}
    tensor_bytes=sum({t.untyped_storage().data_ptr():t.untyped_storage().nbytes()
                      for t in _walk(old) if type(t) is torch.Tensor}.values())
    dense_bytes=_tree_shallow_bytes(old)+tensor_bytes
    if archive_path is None:
        sealed=[];raw_total=encoded_total=0
        for row in old:
            frame=seal_frame(row)
            raw_total+=_frame_raw_size(frame);encoded_total+=len(frame)
            if raw_total>_MAX_BANK or encoded_total>_MAX_BANK:
                raise ValueError("Episode frame bank bounds")
            sealed.append(frame)
        frames=tuple(sealed)
        del row  # no retained dense episode through loop local
    else:
        frames=read_archive(archive_path,expected_sha256=expected_sha256)
        # Native fingerprint sorts dict keys. For owner replacement also
        # require exact typed row serialization including insertion order.
        if len(frames)!=len(old) or any(_encode_row(row)!=_encode_row(open_frame(frame))
                                       for row,frame in zip(old,frames)):
            raise ValueError("Archive differs from exact ordered native owner")
    _validate_frames(frames,expected_sha256)
    packed=PackedEpisodeBank(frames)
    accounted=_tree_shallow_bytes(packed._packed)+sys.getsizeof(packed)
    if accounted>=dense_bytes:raise ValueError("Frame tree is not smaller than dense owner")
    owner.episodes=packed;owner._episode_keys_owner_id=id(packed)
    del old
    gc.collect()
    still_live=sum(r() is not None for r in refs.values())
    if still_live:
        unpack_packed_bank(owner,expected_sha256=expected_sha256,disposable=True)
        raise RuntimeError("Framed native owner retains source objects")
    return dict(records=len(frames),dense_tensor_storage_bytes=tensor_bytes,dense_tree_accounted_bytes=dense_bytes,
                frame_payload_bytes=sum(map(len,frames)),frame_raw_bytes=sum(map(_frame_raw_size,frames)),
                packed_tree_accounted_bytes=accounted,tensor_objects=len(refs),
                dense_tensor_objects_still_live=still_live,exact_sha256=expected_sha256,
                archive_loaded=archive_path is not None)
