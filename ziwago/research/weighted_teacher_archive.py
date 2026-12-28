"""Portable exact authenticated weighted teacher row ledger checkpoint."""
from __future__ import annotations
import hashlib,json,struct
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .weighted_teacher_ledger import WeightedTeacherLedger
MAGIC=b"LANEWT01"
HEADER=struct.Struct("<8sI")
def pack(ledger):
    rows=[];body=[]
    for key,(digest,x,y,w) in ledger.active.items():
        dt="<f4" if x.dtype==torch.float32 else "<f8" if x.dtype==torch.float64 else None
        if dt is None:raise ValueError("unsupported teacher row dtype")
        rows.append(dict(case=key,digest=digest,rows=len(x),dtype=dt))
        body.extend((x.contiguous().numpy().astype(dt,copy=False).tobytes(),y.contiguous().numpy().astype("<i8",copy=False).tobytes(),w.contiguous().numpy().astype("<f8",copy=False).tobytes()))
    meta=dict(vocab_sha256=data_sha256(ledger.vocab),coordinates=ledger.coordinates,width=ledger.width,ridge=ledger.ridge,max_rows=ledger.max_rows,active=rows,used=sorted(ledger.used),ledger_sha256=ledger.sha256())
    raw=json.dumps(meta,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    return HEADER.pack(MAGIC,len(raw))+raw+b"".join(body)
def restore(blob,vocab,coordinates,expected_sha256,*,max_bytes=64*1024*1024):
    if type(blob) is not bytes or len(blob)>max_bytes or len(blob)<HEADER.size or hashlib.sha256(blob).hexdigest()!=expected_sha256:raise ValueError("teacher archive integrity mismatch")
    magic,n=HEADER.unpack_from(blob)
    if magic!=MAGIC or n>len(blob)-HEADER.size:raise ValueError("invalid teacher archive header")
    try:m=json.loads(blob[HEADER.size:HEADER.size+n])
    except (ValueError,TypeError) as exc:raise ValueError("invalid teacher archive metadata") from exc
    if m.get("vocab_sha256")!=data_sha256(tuple(vocab)) or m.get("coordinates")!=coordinates:raise ValueError("teacher archive wrong owner coordinate")
    l=WeightedTeacherLedger(vocab,coordinates,m["width"],ridge=m["ridge"],max_rows=m["max_rows"])
    pos=HEADER.size+n;used=m["used"];active=m["active"]
    if not isinstance(used,list) or len(set(used))!=len(used) or any(type(i) is not str for i in used) or not active:raise ValueError("invalid archive identity inventory")
    for r in active:
        case=r["case"];digest=r["digest"];count=r["rows"];dt=r["dtype"]
        if type(case) is not str or case in l.active or case not in used or type(digest) is not str or len(digest)!=64 or type(count) is not int or count<1 or dt not in ("<f4","<f8"):raise ValueError("invalid archived source receipt")
        size=count*l.width*np.dtype(dt).itemsize
        if pos+size+count*16>len(blob):raise ValueError("truncated teacher payload")
        x=torch.from_numpy(np.frombuffer(blob,dtype=dt,count=count*l.width,offset=pos).copy()).reshape(count,l.width);pos+=size
        y=torch.from_numpy(np.frombuffer(blob,dtype="<i8",count=count,offset=pos).copy());pos+=8*count
        w=torch.from_numpy(np.frombuffer(blob,dtype="<f8",count=count,offset=pos).copy());pos+=8*count
        if not bool(torch.isfinite(x).all() and (x.norm(dim=1)>0).all() and torch.isfinite(w).all() and (w>0).all()) or not set(y.tolist())<=set(vocab):raise ValueError("invalid archived native rows")
        l.active[case]=(digest,x,y,w)
    l.used=set(used)
    if pos!=len(blob) or l.report()["rows"]>l.max_rows or l.sha256()!=m["ledger_sha256"]:raise ValueError("teacher archive exact state mismatch")
    return l
