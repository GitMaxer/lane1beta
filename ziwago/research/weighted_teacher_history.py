"""Research-only authenticated original-row deduplicated teacher history.

Snapshots reference immutable source row records; no native hippocampal
history mutation or inferred factual validity. Owner-held archive hash required.
"""
from __future__ import annotations
import hashlib,json,struct,zlib,re
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .weighted_teacher_ledger import WeightedTeacherLedger
from .checkpoint_series import decompress
HEADER=struct.Struct("<8sI");MAGIC=b"LANETH01"
def sha(b):return hashlib.sha256(b).hexdigest()

class WeightedTeacherHistory:
    def __init__(self,*,max_bytes=64*1024*1024,max_snapshots=1024,compress=True,owner_scope_sha256=None):
        if type(max_bytes) is not int or max_bytes<1 or type(max_snapshots) is not int or max_snapshots<1:raise ValueError("history budget")
        self.max_bytes=max_bytes;self.max_snapshots=max_snapshots;self.compress=bool(compress)
        if owner_scope_sha256 is not None and (type(owner_scope_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}",owner_scope_sha256)):raise ValueError("invalid explicit owner scope")
        self.owner_scope_sha256=owner_scope_sha256;self.owner=None;self.rows={};self.payload={};self.snapshots=[]
    def _owner(self,l):
        return dict(vocab_sha256=data_sha256(l.vocab),coordinates=l.coordinates,width=l.width,ridge=l.ridge,max_rows=l.max_rows,owner_scope_sha256=self.owner_scope_sha256)
    def append(self,l):
        if type(l) is not WeightedTeacherLedger or not l.active or len(self.snapshots)>=self.max_snapshots:raise ValueError("invalid teacher history source")
        owner=self._owner(l)
        if self.owner is not None and owner!=self.owner:raise ValueError("teacher owner coordinate changed")
        if self.snapshots and not set(self.snapshots[-1]["used"])<=l.used:raise ValueError("teacher source history rewind")
        rows=self.rows.copy();payload=self.payload.copy()
        for key,(digest,x,y,w) in l.active.items():
            dt="<f4" if x.dtype==torch.float32 else "<f8" if x.dtype==torch.float64 else None
            if dt is None or x.device.type!="cpu" or not bool(torch.isfinite(x).all() and torch.isfinite(w).all()):raise ValueError("invalid teacher row")
            raw=x.contiguous().numpy().astype(dt,copy=False).tobytes()+y.contiguous().numpy().astype("<i8",copy=False).tobytes()+w.contiguous().numpy().astype("<f8",copy=False).tobytes()
            identity=data_sha256((key,digest,x,y,w))
            if key in rows:
                if rows[key]["identity"]!=identity:raise ValueError("original source row changed")
                continue
            z=zlib.compress(raw) if self.compress else raw;mode="zlib" if len(z)<len(raw) else "raw";p=z if mode=="zlib" else raw
            rows[key]=dict(case=key,digest=digest,identity=identity,rows=len(x),dtype=dt,raw_bytes=len(raw),payload_bytes=len(p),codec=mode,sha256=sha(raw))
            payload[key]=p
        snap=dict(active=list(l.active),used=sorted(l.used),ledger_sha256=l.sha256())
        if self.snapshots:
            prior=self.snapshots[-1];removed=set(prior["active"])-set(snap["active"])
            # Used IDs never revive after original retraction.
            prior_dead=set(prior["used"])-set(prior["active"])
            if prior_dead&set(snap["active"]):raise ValueError("retracted source revived")
        meta=dict(owner=owner,rows=list(rows.values()),snapshots=self.snapshots+[snap])
        raw=json.dumps(meta,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
        if HEADER.size+len(raw)+sum(map(len,payload.values()))>self.max_bytes:raise ValueError("history budget exceeded")
        self.owner=owner;self.rows=rows;self.payload=payload;self.snapshots.append(snap)
        return dict(unique_sources=len(rows),snapshots=len(self.snapshots),stored_payload_bytes=sum(map(len,payload.values())))
    def pack(self):
        if self.owner is None:raise ValueError("empty history")
        raw=json.dumps(dict(owner=self.owner,rows=list(self.rows.values()),snapshots=self.snapshots),separators=(",",":"),sort_keys=True,allow_nan=False).encode()
        return HEADER.pack(MAGIC,len(raw))+raw+b"".join(self.payload[k] for k in self.rows)
class WeightedTeacherHistoryReader:
    def __init__(self,blob,vocab,coordinates,expected_sha256,*,max_bytes=64*1024*1024,max_decoded_bytes=64*1024*1024,max_snapshots=1024,expected_owner_scope_sha256=None):
        if type(blob) is not bytes or type(max_bytes) is not int or type(max_decoded_bytes) is not int or type(max_snapshots) is not int or min(max_bytes,max_decoded_bytes,max_snapshots)<1 or len(blob)>max_bytes or len(blob)<HEADER.size or sha(blob)!=expected_sha256:raise ValueError("history integrity or budget")
        magic,n=HEADER.unpack_from(blob)
        if magic!=MAGIC or n>len(blob)-HEADER.size:raise ValueError("history header")
        try:m=json.loads(blob[HEADER.size:HEADER.size+n])
        except (ValueError,TypeError) as e:raise ValueError("history metadata") from e
        owner=m.get("owner",{});self.vocab=tuple(vocab);self.coordinates=coordinates
        if (expected_owner_scope_sha256 is not None and (type(expected_owner_scope_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}",expected_owner_scope_sha256))) or owner.get("owner_scope_sha256")!=expected_owner_scope_sha256 or owner.get("vocab_sha256")!=data_sha256(self.vocab) or owner.get("coordinates")!=coordinates:
            raise ValueError("history owner scope/coordinate mismatch")
        self.width=owner["width"];self.ridge=owner["ridge"];self.max_rows=owner["max_rows"]
        WeightedTeacherLedger(self.vocab,coordinates,self.width,ridge=self.ridge,max_rows=self.max_rows)
        self.rows={};pos=HEADER.size+n;self.max_decoded_bytes=max_decoded_bytes;self.blob=blob
        for r in m["rows"]:
            key=r["case"];count=r["rows"];dt=r["dtype"];raw=r["raw_bytes"];p=r["payload_bytes"]
            if type(key) is not str or key in self.rows or type(count) is not int or not 1<=count<=self.max_rows or dt not in ("<f4","<f8") or type(raw) is not int or raw!=count*(self.width*np.dtype(dt).itemsize+16) or raw>max_decoded_bytes or type(p) is not int or p<1 or pos+p>len(blob) or r["codec"] not in ("raw","zlib"):
                raise ValueError("invalid history row receipt")
            self.rows[key]=(r,pos);pos+=p
        if pos!=len(blob):raise ValueError("history trailing bytes")
        self.snapshots=m["snapshots"];prior_used=set();prior_active=set()
        if type(self.snapshots) is not list or not 1<=len(self.snapshots)<=max_snapshots:raise ValueError("invalid snapshot list/budget")
        for snap in self.snapshots:
            if type(snap["active"]) is not list or type(snap["used"]) is not list or any(type(i) is not str for i in snap["used"]+snap["active"]):raise ValueError("invalid snapshot inventory")
            active=set(snap["active"]);used=set(snap["used"])
            if not active or len(active)!=len(snap["active"]) or len(used)!=len(snap["used"]) or not active<=set(self.rows) or not active<=used or not prior_used<=used or (prior_used-prior_active)&active:raise ValueError("invalid snapshot lineage")
            prior_used=used;prior_active=active
    def restore(self,index):
        if type(index) is not int or not 0<=index<len(self.snapshots):raise ValueError("invalid snapshot index")
        l=WeightedTeacherLedger(self.vocab,self.coordinates,self.width,ridge=self.ridge,max_rows=self.max_rows)
        snap=self.snapshots[index];decoded=0;count=0
        for key in snap["active"]:
            r,pos=self.rows[key];n=r["rows"];dt=r["dtype"];size=r["raw_bytes"];decoded+=size;count+=n
            if decoded>self.max_decoded_bytes or count>self.max_rows:raise ValueError("snapshot budget")
            p=self.blob[pos:pos+r["payload_bytes"]];raw=decompress(p,size,self.max_decoded_bytes) if r["codec"]=="zlib" else p
            if len(raw)!=size or sha(raw)!=r["sha256"]:raise ValueError("original row content mismatch")
            off=n*self.width*np.dtype(dt).itemsize
            x=torch.from_numpy(np.frombuffer(raw,dtype=dt,count=n*self.width).copy()).reshape(n,self.width)
            y=torch.from_numpy(np.frombuffer(raw,dtype="<i8",count=n,offset=off).copy());w=torch.from_numpy(np.frombuffer(raw,dtype="<f8",count=n,offset=off+8*n).copy())
            digest=r["digest"]
            if data_sha256((key,digest,x,y,w))!=r["identity"] or not bool(torch.isfinite(x).all() and (x.norm(dim=1)>0).all() and torch.isfinite(w).all() and (w>0).all()) or not set(y.tolist())<=set(self.vocab):raise ValueError("invalid original row content")
            l.active[key]=(digest,x,y,w)
        l.used=set(snap["used"])
        if l.sha256()!=snap["ledger_sha256"]:raise ValueError("exact history snapshot mismatch")
        return l
