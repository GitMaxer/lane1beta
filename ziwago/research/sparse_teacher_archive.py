"""Lossless bit-pattern sparse original teacher ledger archive, research only."""
from __future__ import annotations
import hashlib,json,struct
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .weighted_teacher_ledger import WeightedTeacherLedger
HEADER=struct.Struct("<8sI");MAGIC=b"LANEWS02"

def pack(ledger):
    if type(ledger) is not WeightedTeacherLedger or not ledger.active:raise ValueError("nonempty teacher owner")
    rows=[];body=[]
    for key,(digest,x,y,w) in ledger.active.items():
        dt="<f4" if x.dtype==torch.float32 else "<f8" if x.dtype==torch.float64 else None
        if dt is None or x.device.type!="cpu" or not bool(torch.isfinite(x).all()):raise ValueError("unsupported teacher rows")
        raw=x.contiguous().numpy().astype(dt,copy=False).reshape(-1);words=raw.view("<u4" if dt=="<f4" else "<u8")
        mask=words!=0 # preserve negative zero and every actual nonzero bit pattern
        bitmap=np.packbits(mask,bitorder="little").tobytes();values=words[mask].tobytes();dense=raw.tobytes()
        codec="bitmap" if len(bitmap)+len(values)<len(dense) else "dense"
        payload=(bitmap+values) if codec=="bitmap" else dense
        rows.append(dict(case=key,digest=digest,rows=len(x),dtype=dt,codec=codec,nonzero=int(mask.sum()),payload_bytes=len(payload)))
        body.extend((payload,y.contiguous().numpy().astype("<i8",copy=False).tobytes(),w.contiguous().numpy().astype("<f8",copy=False).tobytes()))
    meta=dict(vocab_sha256=data_sha256(ledger.vocab),coordinates=ledger.coordinates,width=ledger.width,ridge=ledger.ridge,max_rows=ledger.max_rows,active=rows,used=sorted(ledger.used),ledger_sha256=ledger.sha256())
    raw=json.dumps(meta,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    return HEADER.pack(MAGIC,len(raw))+raw+b"".join(body)

def restore(blob,vocab,coordinates,expected_sha256,*,max_bytes=64*1024*1024,max_decoded_bytes=64*1024*1024):
    if (type(blob) is not bytes or type(max_bytes) is not int or type(max_decoded_bytes) is not int or len(blob)>max_bytes or len(blob)<HEADER.size or hashlib.sha256(blob).hexdigest()!=expected_sha256):
        raise ValueError("sparse teacher archive integrity mismatch")
    magic,n=HEADER.unpack_from(blob)
    if magic!=MAGIC or n>len(blob)-HEADER.size:raise ValueError("invalid archive header")
    try:m=json.loads(blob[HEADER.size:HEADER.size+n])
    except (ValueError,TypeError) as e:raise ValueError("invalid archive metadata") from e
    if m.get("vocab_sha256")!=data_sha256(tuple(vocab)) or m.get("coordinates")!=coordinates:raise ValueError("wrong teacher coordinate")
    l=WeightedTeacherLedger(vocab,coordinates,m["width"],ridge=m["ridge"],max_rows=m["max_rows"])
    pos=HEADER.size+n;used=m["used"];active=m["active"];decoded=0;totalrows=0
    if type(used) is not list or len(set(used))!=len(used) or any(type(i) is not str for i in used) or type(active) is not list or not active:raise ValueError("invalid source inventory")
    for r in active:
        case=r["case"];digest=r["digest"];count=r["rows"];dt=r["dtype"];codec=r["codec"];nz=r["nonzero"];size=r["payload_bytes"]
        if type(case) is not str or case in l.active or case not in used or type(digest) is not str or len(digest)!=64 or type(count) is not int or count<1 or dt not in ("<f4","<f8") or codec not in ("dense","bitmap") or type(nz) is not int or type(size) is not int:raise ValueError("invalid sparse source receipt")
        total=count*l.width;item=np.dtype(dt).itemsize;decoded+=total*item+count*16;totalrows+=count
        if not 0<=nz<=total or size<1 or decoded>max_decoded_bytes or totalrows>l.max_rows or pos+size+count*16>len(blob):raise ValueError("invalid sparse payload or decoded budget")
        udt="<u4" if dt=="<f4" else "<u8"
        if codec=="dense":
            if size!=total*item:raise ValueError("dense row size")
            raw=np.frombuffer(blob,dtype=dt,count=total,offset=pos).copy()
            if np.count_nonzero(raw.view(udt))!=nz:raise ValueError("nonzero source count")
        else:
            mask_size=(total+7)//8
            if size!=mask_size+nz*item or size>=total*item:raise ValueError("invalid sparse size")
            bits=np.unpackbits(np.frombuffer(blob,dtype="u1",count=mask_size,offset=pos),bitorder="little")
            if bits[total:].any() or int(bits[:total].sum())!=nz:raise ValueError("invalid source bitmap")
            words=np.zeros(total,dtype=udt);values=np.frombuffer(blob,dtype=udt,count=nz,offset=pos+mask_size)
            if np.any(values==0):raise ValueError("noncanonical sparse values")
            words[bits[:total].astype(bool)]=values;raw=words.view(dt)
        pos+=size;x=torch.from_numpy(raw.reshape(count,l.width))
        y=torch.from_numpy(np.frombuffer(blob,dtype="<i8",count=count,offset=pos).copy());pos+=count*8
        w=torch.from_numpy(np.frombuffer(blob,dtype="<f8",count=count,offset=pos).copy());pos+=count*8
        if not bool(torch.isfinite(x).all() and (x.norm(dim=1)>0).all() and torch.isfinite(w).all() and (w>0).all()) or not set(y.tolist())<=set(vocab):raise ValueError("invalid decoded source rows")
        l.active[case]=(digest,x,y,w)
    l.used=set(used)
    if pos!=len(blob) or l.sha256()!=m["ledger_sha256"]:raise ValueError("exact sparse teacher ledger mismatch")
    return l
