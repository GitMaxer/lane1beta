"""Research-only exact content-addressed history of exported CPU runtime trees.

Cross-frame tensor bytes deduplicate by exact dtype/shape/content. Distinct
same-value tensors within one frame remain distinct objects; original aliases
retain the same local tensor identity. No pickle or runtime code execution.
"""
from __future__ import annotations
import hashlib,json,math,struct,zlib
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .checkpoint_series import decompress
HEADER=struct.Struct("<8sI");MAGIC=b"LANETT01"
HEADER_Z=struct.Struct("<8sII");MAGIC_Z=b"LANETZ01"
TYPES={str(t):t for t in (torch.float32,torch.float64,torch.float16,torch.bfloat16,torch.int64,torch.int32,torch.int16,torch.int8,torch.uint8,torch.bool)}
def sha(x):return hashlib.sha256(x).hexdigest()
def js(x):return json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
def metadata_bytes(raw,compress):
    if compress:
        z=zlib.compress(raw)
        if HEADER_Z.size+len(z)<HEADER.size+len(raw):return HEADER_Z.pack(MAGIC_Z,len(z),len(raw))+z
    return HEADER.pack(MAGIC,len(raw))+raw
def tensor_bytes(t):
    if t.device.type!="cpu" or str(t.dtype) not in TYPES or t.layout!=torch.strided or t.is_neg() or t.is_conj() or t.storage_offset()!=0 or torch._debug_has_internal_overlap(t)!=0:
        raise ValueError("unsupported runtime history tensor layout")
    return t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
def primitive(v):
    if v is None or type(v) in (str,int,bool):return ["p",v]
    if type(v) is float:return ["f",struct.pack("<d",v).hex()]
    if type(v) is bytes:return ["b",v.hex()]
    raise ValueError("unsupported runtime tree primitive")
def unprimitive(x):
    k,v=x
    if k=="p" and (v is None or type(v) in (str,int,bool)):return v
    if k=="f" and type(v) is str:return struct.unpack("<d",bytes.fromhex(v))[0]
    if k=="b" and type(v) is str:return bytes.fromhex(v)
    raise ValueError("invalid primitive encoding")

class TensorTreeHistory:
    def __init__(self,*,max_bytes=64*1024*1024,max_frames=1024,compress=True,compress_metadata=False,max_metadata_bytes=64*1024*1024):
        if type(max_bytes) is not int or max_bytes<1 or type(max_frames) is not int or max_frames<1:raise ValueError("tree history budget")
        self.max_bytes=max_bytes;self.max_frames=max_frames;self.compress=bool(compress);self.compress_metadata=bool(compress_metadata);self.max_metadata_bytes=max_metadata_bytes
        self.records={};self.payload={};self.frames=[]
    def append(self,tree):
        if len(self.frames)>=self.max_frames:raise ValueError("tree history frame budget")
        records=self.records.copy();payload=self.payload.copy();local={};keys=[];storage_owners={}
        def encode(v):
            if isinstance(v,torch.Tensor):
                ident=id(v)
                if ident in local:return ["t",local[ident]]
                raw=tensor_bytes(v)
                storage=v.untyped_storage()
                if storage.nbytes():
                    storage_id=storage._cdata
                    if storage_id in storage_owners and storage_owners[storage_id]!=ident:
                        raise ValueError("distinct tensor views share storage; unsupported history alias")
                    storage_owners[storage_id]=ident
                key=data_sha256(v);i=len(keys);local[ident]=i;keys.append([key,list(v.stride())])
                if key not in records:
                    p=zlib.compress(raw) if self.compress else raw;codec="zlib" if len(p)<len(raw) else "raw";p=p if codec=="zlib" else raw
                    records[key]=dict(key=key,dtype=str(v.dtype),shape=list(v.shape),raw_bytes=len(raw),payload_bytes=len(p),codec=codec,sha256=sha(raw));payload[key]=p
                return ["t",i]
            if type(v) is dict:return ["d",[[primitive(k),encode(x)] for k,x in v.items()]]
            if type(v) is list:return ["l",[encode(x) for x in v]]
            if type(v) is tuple:return ["q",[encode(x) for x in v]]
            return primitive(v)
        frame=dict(tree=encode(tree),local_keys=keys,sha256=data_sha256(tree))
        frames=self.frames+[frame];meta=js(dict(records=list(records.values()),frames=frames))
        if len(meta)>self.max_metadata_bytes or len(metadata_bytes(meta,self.compress_metadata))+sum(map(len,payload.values()))>self.max_bytes:raise ValueError("tree history total budget")
        self.records=records;self.payload=payload;self.frames=frames
        return dict(frames=len(frames),unique_tensors=len(records),frame_local_tensors=len(keys))
    def pack(self):
        if not self.frames:raise ValueError("empty tree history")
        meta=js(dict(records=list(self.records.values()),frames=self.frames))
        return metadata_bytes(meta,self.compress_metadata)+b"".join(self.payload[k] for k in self.records)

class TensorTreeHistoryReader:
    def __init__(self,blob,expected_sha256,*,max_bytes=64*1024*1024,max_decoded_bytes=64*1024*1024,max_frames=1024,max_metadata_bytes=64*1024*1024):
        if type(blob) is not bytes or len(blob)>max_bytes or len(blob)<HEADER.size or sha(blob)!=expected_sha256:raise ValueError("tree history receipt")
        magic,n=HEADER.unpack_from(blob)
        if magic==MAGIC_Z:
            if len(blob)<HEADER_Z.size:raise ValueError("compressed tree metadata header")
            _,n,raw_n=HEADER_Z.unpack_from(blob);pos=HEADER_Z.size+n
            if pos>len(blob):raise ValueError("compressed tree metadata truncated")
            raw=decompress(blob[HEADER_Z.size:pos],raw_n,max_metadata_bytes)
        elif magic==MAGIC:
            pos=HEADER.size+n
            if pos>len(blob) or n>max_metadata_bytes:raise ValueError("tree history header")
            raw=blob[HEADER.size:pos]
        else:raise ValueError("tree history header")
        m=json.loads(raw);self.records={};self.blob=blob;self.max_decoded_bytes=max_decoded_bytes
        if type(m.get("frames")) is not list or not 1<=len(m["frames"])<=max_frames:raise ValueError("tree history frame count")
        for r in m["records"]:
            key=r["key"];dtype=r["dtype"];shape=r["shape"];raw=r["raw_bytes"];p=r["payload_bytes"]
            if type(key) is not str or key in self.records or dtype not in TYPES or type(shape) is not list or any(type(v) is not int or v<0 for v in shape) or len(shape)>16:raise ValueError("invalid tensor metadata")
            if type(raw) is not int or raw!=math.prod(shape)*torch.empty((),dtype=TYPES[dtype]).element_size() or raw>max_decoded_bytes or type(p) is not int or p<0 or pos+p>len(blob) or r["codec"] not in ("raw","zlib"):raise ValueError("invalid tensor payload")
            self.records[key]=(r,pos);pos+=p
        if pos!=len(blob):raise ValueError("tree history trailing bytes")
        self.frames=m["frames"]
    def frame(self,index):
        if type(index) is not int or not 0<=index<len(self.frames):raise ValueError("history frame index")
        f=self.frames[index];local=f["local_keys"];cache={};decoded=0
        if type(local) is not list:raise ValueError("local tensor inventory")
        def decode(z):
            nonlocal decoded
            kind,v=z
            if kind=="t":
                if type(v) is not int or not 0<=v<len(local):raise ValueError("invalid local tensor reference")
                if v not in cache:
                    entry=local[v]
                    if type(entry) is str:key=entry;stride=None # compatibility with logical-contiguous historical format
                    elif type(entry) is list and len(entry)==2:key,stride=entry
                    else:raise ValueError("invalid tensor layout ref")
                    r,pos=self.records[key];n=r["raw_bytes"];shape=r["shape"];item=torch.empty((),dtype=TYPES[r["dtype"]]).element_size()
                    if stride is not None and (type(stride) is not list or len(stride)!=len(shape) or any(type(i) is not int or i<0 for i in stride)):raise ValueError("invalid tensor stride")
                    span=(1+sum((m-1)*s for m,s in zip(shape,stride,strict=True)))*item if stride is not None and math.prod(shape)>0 else n
                    decoded+=max(n,span)
                    if decoded>self.max_decoded_bytes:raise ValueError("frame tensor decode budget")
                    p=self.blob[pos:pos+r["payload_bytes"]];raw=decompress(p,n,self.max_decoded_bytes) if r["codec"]=="zlib" else p
                    if len(raw)!=n or sha(raw)!=r["sha256"]:raise ValueError("tensor payload mismatch")
                    t=torch.empty(tuple(r["shape"]),dtype=TYPES[r["dtype"]]) if n==0 else torch.frombuffer(bytearray(raw),dtype=torch.uint8).view(TYPES[r["dtype"]]).reshape(r["shape"])
                    if stride is not None and tuple(t.stride())!=tuple(stride):
                        restored=torch.empty_strided(tuple(shape),tuple(stride),dtype=TYPES[r["dtype"]])
                        if torch._debug_has_internal_overlap(restored)!=0:raise ValueError("overlapping history tensor stride")
                        restored.copy_(t);t=restored
                    if data_sha256(t)!=key or stride is not None and tuple(t.stride())!=tuple(stride):raise ValueError("exact tensor receipt mismatch")
                    cache[v]=t
                return cache[v]
            if kind=="d":
                d={}
                for k,x in v:
                    key=unprimitive(k)
                    if key in d:raise ValueError("duplicate runtime tree key")
                    d[key]=decode(x)
                return d
            if kind in ("l","q"):
                a=[decode(x) for x in v];return a if kind=="l" else tuple(a)
            return unprimitive(z)
        out=decode(f["tree"])
        if data_sha256(out)!=f["sha256"]:raise ValueError("native runtime tree hash mismatch")
        return out
