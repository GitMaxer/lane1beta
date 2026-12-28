"""Opt-in portable, bounded data-only history of isolated native owners.

One byte envelope binds caller-attested owner scope and exact archived frame
inventory. A separately trusted digest is required (not an identity signature).
Readers restore only the requested frame; not a whole-organism serializer.
"""
from __future__ import annotations
import hashlib,json,struct,zlib
from .checkpoint_series import CheckpointSeries,CheckpointSeriesReader,decompress
from .tensor_tree_history import TensorTreeHistory,TensorTreeHistoryReader
from .resource_owner_checkpoint import ResourceOwnerCheckpoint,reconstruct,valid_scope
from ziwago.organism.trainer_handoff import data_sha256

HEADER=struct.Struct("<8sIIII");MAGIC=b"LANEDH01"
def sha(blob):return hashlib.sha256(blob).hexdigest()
def json_bytes(obj):return json.dumps(obj,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
def take_file(path,*,max_bytes=64*1024*1024):
    # No unbounded read, no pickle, caller controls the local path.
    with open(path,"rb") as f:raw=f.read(max_bytes+1)
    if len(raw)>max_bytes:raise ValueError("durable history file budget")
    return raw

def pack(checkpoints,scope,*,split=True,payload_codec_search=False,max_delta_depth=0,max_bytes=64*1024*1024,max_frames=1024,max_meta=8*1024*1024):
    if not valid_scope(scope) or type(max_bytes) is not int or max_bytes<1 or type(max_frames) is not int or max_frames<1 or type(max_meta) is not int or max_meta<1:raise ValueError("invalid durable owner budget/scope")
    h=TensorTreeHistory(compress_metadata=True,payload_codec_search=payload_codec_search,max_delta_depth=max_delta_depth,max_bytes=max_bytes,max_frames=max_frames,max_metadata_bytes=max_meta)
    r=CheckpointSeries(max_series_bytes=max_bytes,max_frames=max_frames);rows=[]
    for z in checkpoints:
        if len(rows)>=max_frames:raise ValueError("durable owner frame budget")
        full=reconstruct(z,scope,z.receipt_sha256)
        row=dict(full_sha256=z.full_sha256)
        if split:
            h.append(z.partial);r.append(z.resource)
            row.update(partial_sha256=z.partial_sha256,resource_sha256=z.resource_sha256,receipt_sha256=z.receipt_sha256)
        else:h.append(full)
        rows.append(row)
    if not rows:raise ValueError("empty durable owner history")
    tensor=h.pack();resource=r.pack() if split else b""
    meta=json_bytes(dict(scope=scope,mode="split" if split else "full",frames=rows,tensor_sha256=sha(tensor),resource_sha256=sha(resource)))
    if len(meta)>max_meta:raise ValueError("durable manifest budget")
    z=zlib.compress(meta)
    if HEADER.size+len(z)+len(tensor)+len(resource)>max_bytes:raise ValueError("durable archive budget")
    return HEADER.pack(MAGIC,len(z),len(meta),len(tensor),len(resource))+z+tensor+resource

class DurableOwnerHistoryReader:
    def __init__(self,blob,scope,expected_sha256,*,max_bytes=64*1024*1024,max_frames=1024,max_meta=8*1024*1024,max_decoded_bytes=64*1024*1024):
        if not valid_scope(scope) or not valid_scope(expected_sha256) or type(blob) is not bytes or len(blob)>max_bytes or len(blob)<HEADER.size or sha(blob)!=expected_sha256:raise ValueError("durable archive receipt")
        magic,n,raw_n,t,r=HEADER.unpack_from(blob)
        if magic!=MAGIC or n<1 or t<1 or HEADER.size+n+t+r!=len(blob):raise ValueError("durable archive length")
        pos=HEADER.size+n
        try:m=json.loads(decompress(blob[HEADER.size:pos],raw_n,max_meta))
        except (ValueError,TypeError) as e:raise ValueError("durable manifest") from e
        if type(m) is not dict or m.get("scope")!=scope or m.get("mode") not in ("split","full") or type(m.get("frames")) is not list or not 1<=len(m["frames"])<=max_frames:raise ValueError("durable archive scope/frame")
        split=m["mode"]=="split"
        fields={"full_sha256","partial_sha256","resource_sha256","receipt_sha256"} if split else {"full_sha256"}
        if any(type(x) is not dict or set(x)!=fields or any(not valid_scope(v) for v in x.values()) for x in m["frames"]):raise ValueError("durable frame inventory")
        tensor,resource=blob[pos:pos+t],blob[pos+t:]
        if sha(tensor)!=m.get("tensor_sha256") or sha(resource)!=m.get("resource_sha256") or split!=bool(resource):raise ValueError("durable component receipt")
        self.tensor=TensorTreeHistoryReader(tensor,m["tensor_sha256"],max_bytes=max_bytes,max_frames=max_frames,max_metadata_bytes=max_meta,max_decoded_bytes=max_decoded_bytes)
        self.resource=CheckpointSeriesReader(resource,m["resource_sha256"],max_bytes=max_bytes,max_frames=max_frames,max_frame_bytes=max_decoded_bytes) if split else None
        self.frames=tuple(m["frames"]);self.scope=scope
        if len(self.tensor.frames)!=len(self.frames) or split and len(self.resource.entries)!=len(self.frames):raise ValueError("durable frame inventory mismatch")
    @classmethod
    def from_file(cls,path,scope,expected_sha256,**kw):
        return cls(take_file(path,max_bytes=kw.get("max_bytes",64*1024*1024)),scope,expected_sha256,**kw)
    def frame(self,index,*,payload_memo_bytes=0):
        if type(index) is not int or not 0<=index<len(self.frames):raise ValueError("durable frame index")
        x=self.frames[index];partial=self.tensor.frame(index,payload_memo_bytes=payload_memo_bytes)
        if self.resource is None:
            if data_sha256(partial)!=x["full_sha256"]:raise ValueError("durable full receipt")
            return partial
        z=ResourceOwnerCheckpoint(self.scope,partial,self.resource.frame(index),x["partial_sha256"],x["resource_sha256"],x["full_sha256"],x["receipt_sha256"])
        return reconstruct(z,self.scope,z.receipt_sha256)

def publish_atomic(path,blob,expected_sha256,*,max_bytes=64*1024*1024):
    """Atomically publish a new immutable local artifact without replacement.

    Same-directory temp content fsync, no-overwrite link, directory fsync.
    A pre-existing byte-identical regular file is an idempotent success; a
    differing file is a refusal. Caller owns the publication directory.
    """
    import os,stat,tempfile
    from pathlib import Path
    p=Path(path)
    # This strong POSIX durability contract has no verified Windows-equivalent
    # directory fsync here. Refuse before creating a temporary or final file,
    # rather than publishing and then failing on missing OS flags.
    if not hasattr(os,"O_NOFOLLOW") or not hasattr(os,"O_DIRECTORY"):
        raise NotImplementedError("atomic durable publication requires POSIX directory fsync")
    if type(blob) is not bytes or len(blob)>max_bytes or not valid_scope(expected_sha256) or sha(blob)!=expected_sha256:raise ValueError("publication receipt")
    parent=p.parent
    def verify_existing():
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,"rb") as f:
            s=os.fstat(f.fileno())
            if not stat.S_ISREG(s.st_mode) or s.st_size!=len(blob):raise ValueError("existing durable artifact differs")
            h=hashlib.sha256()
            for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
            if h.hexdigest()!=expected_sha256:raise ValueError("existing durable artifact differs")
    fd,temp=tempfile.mkstemp(prefix=".lane-owner-pending-",dir=parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(blob);f.flush();os.fsync(f.fileno())
        try:os.link(temp,p,follow_symlinks=False)
        except FileExistsError:verify_existing()
        verify_existing()
        dirfd=os.open(parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(dirfd)
        finally:os.close(dirfd)
    finally:
        os.unlink(temp)
    return expected_sha256
