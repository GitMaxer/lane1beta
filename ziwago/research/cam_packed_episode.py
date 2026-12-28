"""Lossless bounded disposable resident episode tensor bank.

Exact value/shape/dtype bytes, no lossy threshold, no hidden dense copy.
Only CPU dense episodes; explicit packing must reject writes. Native list
reads materialize individual records on demand; no persistent decoded cache.
"""
from __future__ import annotations
from dataclasses import dataclass
import gc,math,sys,weakref,zlib
import numpy as np
import torch

_DTYPES={str(t):t for t in (torch.float32,torch.float64,torch.float16,torch.bfloat16,
                            torch.int64,torch.int32,torch.int16,torch.int8,torch.uint8,torch.bool)}
_MAX_TENSOR_BYTES=8*1024*1024


@dataclass(frozen=True,slots=True)
class PackedTensor:
    dtype:str
    shape:tuple[int,...]
    codec:str
    payload:bytes
    raw_nbytes:int

    @classmethod
    def seal(cls,t):
        if (type(t) is not torch.Tensor or t.layout!=torch.strided or t.device.type!="cpu"
            or str(t.dtype) not in _DTYPES or t.requires_grad or t.numel()*t.element_size()>_MAX_TENSOR_BYTES):
            raise ValueError("Bounded native CPU tensor required")
        t=t.detach().contiguous()
        raw=t.reshape(-1).view(torch.uint8).numpy().tobytes()
        choices=[("raw",raw),("zlib",zlib.compress(raw,6))]
        if t.numel() and bool(((t==0)|(t==1)).all()):
            bits=np.packbits(t.reshape(-1).to(torch.uint8).numpy(),bitorder="little").tobytes()
            reconstructed=torch.from_numpy(np.unpackbits(np.frombuffer(bits,dtype=np.uint8),bitorder="little",count=t.numel()).copy()).to(t.dtype)
            if reconstructed.view(torch.uint8).numpy().tobytes()==raw:choices.append(("bits",bits))
        codec,payload=min(choices,key=lambda p:(len(p[1]),p[0]))
        return cls(str(t.dtype),tuple(t.shape),codec,payload,len(raw))

    def tensor(self):
        if self.dtype not in _DTYPES or type(self.shape) is not tuple or any(type(i) is not int or i<0 for i in self.shape):
            raise ValueError("Invalid packed shape/dtype")
        dtype=_DTYPES[self.dtype];itemsize=torch.empty((),dtype=dtype).element_size()
        n=math.prod(self.shape)
        if n*itemsize!=self.raw_nbytes or not 0<=self.raw_nbytes<=_MAX_TENSOR_BYTES:
            raise ValueError("Invalid packed tensor size")
        if self.codec=="bits":
            if len(self.payload)!=(n+7)//8:raise ValueError("Invalid packed bit length")
            x=np.unpackbits(np.frombuffer(self.payload,dtype=np.uint8),bitorder="little",count=n).copy()
            return torch.from_numpy(x).to(dtype).reshape(self.shape)
        if self.codec=="raw":raw=self.payload
        elif self.codec=="zlib":
            d=zlib.decompressobj();raw=d.decompress(self.payload,self.raw_nbytes+1)
            if not d.eof or d.unconsumed_tail or d.unused_data or len(raw)>self.raw_nbytes:
                raise ValueError("Invalid bounded compressed tensor")
        else:raise ValueError("Unknown packed tensor codec")
        if len(raw)!=self.raw_nbytes:raise ValueError("Packed tensor length mismatch")
        if not raw:return torch.empty(self.shape,dtype=dtype)
        return torch.frombuffer(bytearray(raw),dtype=dtype).reshape(self.shape)


@dataclass(frozen=True,slots=True)
class PackedMap:
    items:tuple

@dataclass(frozen=True,slots=True)
class PackedList:
    items:tuple


def _seal_tree(value,depth=0):
    if depth>20:raise ValueError("Bounded episode tree")
    if type(value) is torch.Tensor:return PackedTensor.seal(value)
    if type(value) is dict:
        if any(type(k) not in (str,int) for k in value):raise ValueError("Episode dictionary keys must be native identities")
        return PackedMap(tuple((k,_seal_tree(v,depth+1)) for k,v in value.items()))
    if type(value) is list:return PackedList(tuple(_seal_tree(v,depth+1) for v in value))
    if type(value) is tuple:return tuple(_seal_tree(v,depth+1) for v in value)
    if value is None or type(value) in (str,int,float,bool,bytes):return value
    raise ValueError(f"Unsupported native episode metadata: {type(value).__name__}")


def _unseal_tree(value):
    if type(value) is PackedTensor:return value.tensor()
    if type(value) is PackedMap:return {k:_unseal_tree(v) for k,v in value.items}
    if type(value) is PackedList:return [_unseal_tree(v) for v in value.items]
    if type(value) is tuple:return tuple(_unseal_tree(v) for v in value)
    return value


class PackedEpisodeBank(list):
    """List-compatible *read* interface with only compressed rows resident."""
    def __init__(self,rows):
        super().__init__()
        self._packed=tuple(rows)
        self.materialized_rows=0
    def __len__(self):return len(self._packed)
    def __iter__(self):
        for i in range(len(self)):yield self[i]
    def __getitem__(self,index):
        if isinstance(index,slice):return [self[i] for i in range(*index.indices(len(self)))]
        self.materialized_rows+=1
        row=self._packed[index]
        if type(row) is bytes:
            from .cam_episode_frames import open_frame
            return open_frame(row)
        return _unseal_tree(row)
    def copy(self):return list(self)
    def __deepcopy__(self,memo):
        other=PackedEpisodeBank(self._packed);memo[id(self)]=other;return other
    def _no_write(self,*a,**k):raise RuntimeError("Packed disposable episode bank is read-only")
    __setitem__=__delitem__=append=extend=insert=pop=remove=clear=sort=reverse=__iadd__=__imul__=_no_write


def _walk(value):
    yield value
    if isinstance(value,dict):
        for k,v in value.items():yield from _walk(k);yield from _walk(v)
    elif isinstance(value,(list,tuple)):
        for v in value:yield from _walk(v)
    elif type(value) in (PackedMap,PackedList):
        yield from _walk(value.items)
    elif type(value) is PackedTensor:
        yield from _walk(value.dtype);yield from _walk(value.shape);yield from _walk(value.codec)
        yield from _walk(value.payload);yield from _walk(value.raw_nbytes)


def _tree_shallow_bytes(value):
    seen=set();total=0
    for x in _walk(value):
        if id(x) in seen:continue
        seen.add(id(x));total+=sys.getsizeof(x)
    return total


def unpack_packed_bank(owner,*,expected_sha256,disposable=False):
    from ziwago.organism.trainer_handoff import data_sha256
    if disposable is not True or type(owner.episodes) is not PackedEpisodeBank:
        raise ValueError("Exact disposable packed owner required")
    restored=list(owner.episodes)
    if data_sha256(restored)!=expected_sha256:raise RuntimeError("Unpacked native bank digest mismatch")
    owner.episodes=restored;owner._episode_keys_owner_id=id(restored)


def assert_writable_episode_bank(owner):
    if type(owner.episodes) is PackedEpisodeBank:
        raise RuntimeError("Packed disposable episode bank is read-only; unpack before mutation")


def install_packed_bank(owner,*,expected_sha256,disposable=False):
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.memory.hippocampus import Hippocampus
    if (type(owner) is not Hippocampus or disposable is not True or type(owner.episodes) is not list
        or not 1<=len(owner.episodes)<=256 or data_sha256(owner.episodes)!=expected_sha256):
        raise ValueError("Exact bounded disposable dense bank required")
    old=owner.episodes
    tensors={id(t):weakref.ref(t) for t in _walk(old) if type(t) is torch.Tensor}
    storages={}
    for t in _walk(old):
        if type(t) is torch.Tensor:storages[t.untyped_storage().data_ptr()]=t.untyped_storage().nbytes()
    tensor_bytes=sum(storages.values())
    dense_tree_accounted=_tree_shallow_bytes(old)+tensor_bytes
    packed=PackedEpisodeBank(_seal_tree(row) for row in old)
    # Exact logical data-tree receipt from actual decoded native rows.
    if data_sha256(list(packed))!=expected_sha256:raise RuntimeError("Lossless packing failed exact native value tree")
    fields=[t for t in _walk(packed._packed) if type(t) is PackedTensor]
    payload=sum(len(t.payload) for t in fields)
    if payload>=tensor_bytes:raise ValueError("Packed tensor payload not smaller than dense storage")
    # Replace the actual resident list, not an auxiliary comparison view.
    owner.episodes=packed
    owner._episode_keys_owner_id=id(packed)
    del old
    # The generator loop's last local tensor reference must not keep old
    # dense storage alive. Weak refs expose any non-released source objects.
    try:del t
    except UnboundLocalError:pass
    gc.collect()
    still_live=sum(r() is not None for r in tensors.values())
    if still_live:
        unpack_packed_bank(owner,expected_sha256=expected_sha256,disposable=True)
        raise RuntimeError("Packed native owner retains source dense episode tensors")
    descriptor_bytes=sum(sys.getsizeof(x)+sys.getsizeof(x.shape)+sys.getsizeof(x.payload) for x in fields)
    packed_tree_accounted=_tree_shallow_bytes(packed._packed)+sys.getsizeof(packed)
    return dict(dense_tensor_storage_bytes=tensor_bytes,packed_tensor_payload_bytes=payload,
                packed_tensor_descriptor_plus_payload_shallow_bytes=descriptor_bytes,
                dense_tree_accounted_bytes=dense_tree_accounted,packed_tree_accounted_bytes=packed_tree_accounted,
                tensor_objects=len(tensors),dense_tensor_objects_still_live=still_live,
                packed_codec_counts={k:sum(t.codec==k for t in fields) for k in ("raw","zlib","bits")},
                packed_codec_payload_bytes={k:sum(len(t.payload) for t in fields if t.codec==k) for k in ("raw","zlib","bits")},
                records=len(packed),exact_sha256=expected_sha256)
