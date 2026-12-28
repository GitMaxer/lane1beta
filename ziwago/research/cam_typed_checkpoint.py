"""Experimental ordered-word exact residuals for dtype-attested own checkpoints.

Storage dtype is determined by actual trusted canonical tensor bytes and
serialized ZIP storage member digests, not guessed from a file name.
"""
from dataclasses import dataclass
from types import MappingProxyType
from pathlib import Path
import hashlib,sys
import numpy as np
import torch

_DTYPES={torch.float32:4,torch.float16:2,torch.bfloat16:2}
@dataclass(frozen=True,eq=False)
class TypedStorageAttestation:
    file_sha256:str
    members:object
    payload_sha256:str

def attest_typed_storages(payload,path,*,trusted_sha256,disposable=False):
    from .cam_checkpoint_stream import _sha_file,_members,_read_at
    from ziwago.organism.trainer_handoff import data_sha256
    if disposable is not True or sys.byteorder!="little" or type(payload) is not dict:
        raise ValueError("Exact trusted own little-endian canonical checkpoint")
    size,sha=_sha_file(path)
    if sha.hex()!=trusted_sha256:raise ValueError("Typed checkpoint source SHA mismatch")
    # Walk data-only canonical tree, record storage aliases with actual dtype.
    owners={};seen=set();pending=[payload]
    while pending:
        x=pending.pop()
        if id(x) in seen:continue
        seen.add(id(x))
        if torch.is_tensor(x):
            if x.device.type!="cpu" or x.layout!=torch.strided:continue
            u=x.untyped_storage();key=(u.data_ptr(),u.nbytes())
            if not u.nbytes():continue
            prior=owners.setdefault(key,[u,set()]);prior[1].add(x.dtype)
        elif type(x) is dict:pending.extend(x.values())
        elif type(x) in (tuple,list):pending.extend(x)
        if len(owners)>100000 or len(seen)>2000000:raise ValueError("Bounded typed checkpoint attestation extent")
    hashes={}
    for (ptr,n),(u,dtypes) in owners.items():
        b=torch.empty(0,dtype=torch.uint8).set_(u,0,(n,),(1,)).numpy()
        h=hashlib.sha256(memoryview(b)).digest()
        # If any bytes match another storage with ambiguous/non-float dtype,
        # the union of dtype owners forbids typed mode for that content.
        hashes.setdefault((n,h),set()).update(dtypes)
    members,_=_members(path,size,1<<20);widths={}
    with Path(path).open("rb") as f:
        for name,(offset,n) in members.items():
            if not name.startswith("data/") or not n:continue
            h=hashlib.sha256()
            for at in range(offset,offset+n,1<<20):h.update(_read_at(f,at,min(1<<20,offset+n-at)))
            dtypes=hashes.get((n,h.digest()),set())
            if len(dtypes)==1:
                dtype=next(iter(dtypes));width=_DTYPES.get(dtype)
                if width is not None and n%width==0:widths[name]=width
    if _sha_file(path)!=(size,sha):raise RuntimeError("Typed attestation source changed")
    return TypedStorageAttestation(sha.hex(),MappingProxyType(widths),data_sha256(payload))

from .cam_ordered_words import ordered_residual,restore_ordered
