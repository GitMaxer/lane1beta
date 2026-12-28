"""Research-only bounded authenticated arbitrary-row native latent archive read."""
from __future__ import annotations
import numpy as np
import torch
from .native_count_latency_archive import decode_latency
def gather_rows(archive,indices,*,expected_sha256,max_bytes=16*1024*1024):
    if (archive.archive_sha256!=expected_sha256 or archive._digest()!=expected_sha256
        or archive.count.archive_sha256!=archive.count._digest()):raise ValueError("archive receipt mismatch")
    n,d=archive.shape;count=archive.count
    if (not indices or len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<n for i in indices)
        or type(max_bytes) is not int or max_bytes<1 or len(indices)*d*10>max_bytes
        or tuple(count.shape)!=tuple(archive.shape) or count.denominator!=archive.n
        or len(archive.offsets)!=n+1 or archive.offsets[0]!=0 or np.any(archive.offsets[1:]<archive.offsets[:-1])):
        raise ValueError("unbound/over-budget native row selection")
    ix=np.asarray(indices,dtype=np.int64);group=count.group;rowbytes=group//8;stride=n*rowbytes;pos=0
    a=np.zeros((len(ix),d//group,group),dtype=np.uint16)
    for g,width in enumerate(count.widths):
        for plane in range(width):
            p=np.frombuffer(count.payload[pos:pos+stride],dtype=np.uint8).reshape(n,rowbytes)[ix];pos+=stride
            a[:,g,:]|=np.unpackbits(p,axis=-1,count=group,bitorder="little").astype(np.uint16)<<plane
    if pos!=len(count.payload) or a.max()>archive.n:raise ValueError("invalid native count archive code")
    a=a.reshape(len(ix),d);present=a>0
    dt=np.dtype("u1" if archive.n<=255 else "<u2");payload=np.frombuffer(archive.payload,dtype=dt)
    if len(payload)!=int(archive.offsets[-1]):raise ValueError("invalid native latency range")
    b=np.zeros_like(a)
    for row,i in enumerate(ix):
        lo,hi=int(archive.offsets[i]),int(archive.offsets[i+1]);v=payload[lo:hi]
        if len(v)!=int(present[row].sum()) or np.any(v==0) or np.any(v>archive.n):raise ValueError("invalid conditional code presence")
        b[row,present[row]]=v
    rates=torch.from_numpy(a.astype(np.float32))/archive.n
    code=torch.from_numpy(b.astype(np.float32))/archive.n
    return rates,decode_latency(code,archive.n)
