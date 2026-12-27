"""Offline exact binary event archive prototype. Never used by living ticks.

Each frame is represented by a bitset or a sparse index list. A non-keyframe
may encode XOR with the immediately previous decoded frame. The codec keeps
an explicit observed-zone mask for every tick (unobserved != zero events).
It accepts bool arrays only; users must separately validate raw float spikes
before conversion. Structural header, payload and source anchor are checksummed;
a caller must pin the anchor externally to establish source authenticity.
"""
from __future__ import annotations

from hashlib import sha256
import struct
import numpy as np

_MAGIC = b"L1BEv1\0\0"
_HEADER = struct.Struct("<8sIIIIQI32s")  # tick count, Z, B, P, start_tick, key period, anchor
_RECORD = struct.Struct("<BI")           # mode and byte length
_MAX_EVENTS = 1 << 27                    # bounded reconstructed bool elements
_MAX_TICKS = 1 << 20
_MAX_ZONES = 1 << 16
_U64_MAX = (1 << 64) - 1


def _index_dtype(n):
    return np.dtype("<u2" if n <= 65536 else "<u4")


def _shape(t, z, b, p, tick, key):
    if (not all(type(v) is int and v > 0 for v in (t,z,b,p,key))
            or type(tick) is not int or tick < 0 or tick + t - 1 > _U64_MAX
            or t > _MAX_TICKS or z > _MAX_ZONES or key > _MAX_TICKS
            or t*z*b*p > _MAX_EVENTS):
        raise ValueError("unsupported or unbounded event geometry/tick range")
    return z*b*p


def _anchor(anchor):
    if not isinstance(anchor, bytes) or len(anchor) != 32:
        raise ValueError("source anchor must be exactly 32 bytes")
    return anchor


def _packed(v):
    return np.packbits(v, bitorder="little").tobytes()


def _unpacked(data, width):
    if len(data) != (width+7)//8:
        raise ValueError("invalid packed length")
    data = np.frombuffer(data, dtype=np.uint8)
    if width % 8 and int(data[-1]) >> (width % 8):
        raise ValueError("noncanonical padding")
    return np.unpackbits(data, count=width, bitorder="little").astype(bool)


def encode(events: np.ndarray, observed: np.ndarray, *, start_tick: int,
           source_anchor: bytes, key_period: int = 64) -> bytes:
    if (not isinstance(events, np.ndarray) or events.dtype != np.bool_
            or events.ndim != 4 or not isinstance(observed, np.ndarray)
            or observed.dtype != np.bool_ or observed.shape != events.shape[:2]):
        raise ValueError("require bool events [tick,zone,batch,neuron] and bool observed [tick,zone]")
    t,z,b,p=map(int,events.shape)
    n=_shape(t,z,b,p,start_tick,key_period)
    anchor=_anchor(source_anchor)
    header=_HEADER.pack(_MAGIC,t,z,b,p,start_tick,key_period,anchor)
    dtype=_index_dtype(n)
    output=bytearray(header)
    prev=None
    for i,frame in enumerate(events):
        if bool(frame[~observed[i]].any()):
            raise ValueError("unobserved zones must carry no events; use observed mask explicitly")
        flat=frame.reshape(-1)
        output.extend(_packed(observed[i]))
        # Prefer ordinary bitpack on equal cost. Only materialize sparse
        # index arrays if their bytes are strictly smaller than bitpack.
        mode,payload=0,_packed(flat)
        nonzero=int(np.count_nonzero(flat))
        if nonzero*dtype.itemsize < len(payload):
            mode,payload=1,np.flatnonzero(flat).astype(dtype,copy=False).tobytes()
        if prev is not None and i%key_period:
            residual=np.logical_xor(flat,prev)
            nz=int(np.count_nonzero(residual))
            if nz*dtype.itemsize < len(payload):
                mode,payload=2,np.flatnonzero(residual).astype(dtype,copy=False).tobytes()
        output.extend(_RECORD.pack(mode,len(payload)))
        output.extend(payload)
        prev=flat
    output.extend(sha256(output).digest())
    return bytes(output)


def decode(blob: bytes, *, source_anchor: bytes, start_tick: int | None = None):
    """Return exact reconstructed events, masks, and recorded tick/shape.

    Reject unknown codecs, changed checksum/source, malformed frame lengths,
    duplicate/out-of-order sparse indices, unknown payloads and trailing bytes.
    Caller-provided source anchor is mandatory; no checkpoint/model ownership
    is implied by the untrusted payload itself.
    """
    if not isinstance(blob, bytes) or len(blob) < _HEADER.size+32:
        raise ValueError("invalid packet")
    if sha256(memoryview(blob)[:-32]).digest()!=blob[-32:]:
        raise ValueError("packet checksum mismatch")
    magic,t,z,b,p,tick,key,anchor=_HEADER.unpack_from(blob)
    if magic != _MAGIC or _anchor(source_anchor)!=anchor or (start_tick is not None and tick!=start_tick):
        raise ValueError("codec, source or start tick mismatch")
    n=_shape(t,z,b,p,tick,key)
    dtype=_index_dtype(n)
    end=len(blob)-32;pos=_HEADER.size;mask_bytes=(z+7)//8
    events=np.zeros((t,z,b,p),dtype=bool)
    observed=np.zeros((t,z),dtype=bool)
    view=memoryview(blob)
    modes=[0,0,0]
    for i in range(t):
        if end-pos < mask_bytes+_RECORD.size:
            raise ValueError("truncated frame header")
        observed[i]=_unpacked(view[pos:pos+mask_bytes],z);pos+=mask_bytes
        mode,size=_RECORD.unpack_from(blob,pos);pos+=_RECORD.size
        if mode not in (0,1,2) or (mode==2 and (i==0 or i%key==0)) or size>end-pos or size>(n+7)//8:
            raise ValueError("invalid mode, keyframe or payload length")
        payload=view[pos:pos+size];pos+=size
        flat=events[i].reshape(-1)
        if mode==0:
            flat[:]=_unpacked(payload,n)
        else:
            if size%dtype.itemsize:
                raise ValueError("misaligned sparse index list")
            indices=np.frombuffer(payload,dtype=dtype)
            if len(indices) and (int(indices[-1])>=n or bool((indices[1:]<=indices[:-1]).any())):
                raise ValueError("noncanonical sparse index list")
            if mode==2:
                flat[:]=events[i-1].reshape(-1)
                flat[indices]^=True
            else:
                flat[indices]=True
        if bool(events[i,~observed[i]].any()):
            raise ValueError("decoded unobserved event")
        modes[mode]+=1
    if pos!=end:
        raise ValueError("trailing packet bytes")
    return events,observed,{"start_tick":tick,"end_tick":tick+t-1,"modes":tuple(modes),
                            "key_period":key,"source_sha256":anchor.hex()}
