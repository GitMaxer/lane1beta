"""Lossless binary float blocks for a P123 binding snapshot; no authority."""
import json,struct,zlib
from hashlib import sha256
import numpy as np
from ..purple_vsa2_invariant_persistence_p123.persist import PersistentBinding,LIMIT

MAGIC=b"P130\x01"
def _wire(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def _unzip(blob,limit):
    if type(blob) is not bytes or len(blob)>limit+65536:raise ValueError("bounded compressed stream")
    d=zlib.decompressobj()
    try:out=d.decompress(blob,limit+1)
    except zlib.error as e:raise ValueError("corrupt compressed stream") from e
    if len(out)>limit or not d.eof or d.unused_data or d.unconsumed_tail:raise ValueError("bounded exact stream")
    return out

def pack(binding):
    if type(binding) is not PersistentBinding:raise ValueError("persistent invariant binding")
    raw=binding.snapshot();doc=json.loads(raw)
    cells=doc["payload"]["atlas"]["payload"]["cells"];blocks=[]
    for c in cells:
        v=np.asarray(c[2],dtype="<f8")
        if v.shape!=(64,) or not np.isfinite(v).all():raise ValueError("exact finite cell")
        blocks.append(v.tobytes());c[2]=None
    meta=_wire(doc);payload=struct.pack("<I",len(meta))+meta+b"".join(blocks)
    if len(payload)>LIMIT:raise ValueError("compact snapshot budget")
    return MAGIC+sha256(raw).digest()+struct.pack("<I",len(raw))+zlib.compress(payload,9)

def unpack(blob):
    h=len(MAGIC)
    if type(blob) is not bytes or len(blob)<h+36 or blob[:h]!=MAGIC:raise ValueError("compact version")
    expected=blob[h:h+32];n=struct.unpack("<I",blob[h+32:h+36])[0]
    if n>LIMIT:raise ValueError("raw snapshot budget")
    payload=_unzip(blob[h+36:],LIMIT)
    if len(payload)<4:raise ValueError("metadata length")
    k=struct.unpack("<I",payload[:4])[0]
    if not 0<k<=len(payload)-4:raise ValueError("metadata bound")
    doc=json.loads(payload[4:4+k]);cells=doc["payload"]["atlas"]["payload"]["cells"]
    blocks=payload[4+k:]
    if type(cells) is not list or len(cells)>8192 or len(blocks)!=len(cells)*64*8:raise ValueError("exact cell block size")
    for i,c in enumerate(cells):
        if type(c) is not list or len(c)!=3 or c[2] is not None:raise ValueError("cell metadata")
        v=np.frombuffer(blocks,dtype="<f8",count=64,offset=i*64*8)
        if not np.isfinite(v).all():raise ValueError("finite cell block")
        c[2]=v.tolist()
    raw=_wire(doc)
    if len(raw)!=n or sha256(raw).digest()!=expected:raise ValueError("exact original snapshot digest")
    return raw

def restore(blob,core,*,expected_owner):
    return PersistentBinding.restore(unpack(blob),core,expected_owner=expected_owner)
