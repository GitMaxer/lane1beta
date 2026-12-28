"""Research-only exact content-addressed history of exported CPU runtime trees.

Cross-frame tensor bytes deduplicate by exact dtype/shape/content. Distinct
same-value tensors within one frame remain distinct objects; original aliases
retain the same local tensor identity. No pickle or runtime code execution.
"""
from __future__ import annotations
import hashlib,json,math,struct,zlib
from types import MappingProxyType
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .checkpoint_series import decompress,xor
from .tensor_payload_codec import CODECS,choose as choose_payload,decode as decode_payload
HEADER=struct.Struct("<8sI");MAGIC=b"LANETT01"
HEADER_Z=struct.Struct("<8sII");MAGIC_Z=b"LANETZ01"
MAX_PAYLOAD_MEMO_BYTES=4*1024*1024;MAX_PAYLOAD_MEMO_ENTRIES=256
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
    def __init__(self,*,max_bytes=64*1024*1024,max_frames=1024,compress=True,compress_metadata=False,conservative_metadata_budget=False,payload_codec_search=False,max_delta_depth=0,max_delta_frame_bytes=64*1024*1024,max_tree_depth=128,max_nodes=100_000,max_records=100_000,max_metadata_bytes=64*1024*1024):
        if type(max_bytes) is not int or max_bytes<1 or type(max_frames) is not int or max_frames<1:raise ValueError("tree history budget")
        self.max_bytes=max_bytes;self.max_frames=max_frames;self.compress=bool(compress);self.compress_metadata=bool(compress_metadata);self.conservative_metadata_budget=bool(conservative_metadata_budget);self.max_metadata_bytes=max_metadata_bytes;self.payload_codec_search=bool(payload_codec_search)
        if type(max_delta_depth) is not int or not 0<=max_delta_depth<=32 or type(max_delta_frame_bytes) is not int or max_delta_frame_bytes<1:raise ValueError("tensor delta budget")
        if any(type(q) is not int or q<1 for q in (max_tree_depth,max_nodes,max_records)) or max_tree_depth>256:raise ValueError("tensor tree structure budget")
        self.max_tree_depth=max_tree_depth;self.max_nodes=max_nodes;self.max_records=max_records
        self.max_delta_depth=max_delta_depth;self.max_delta_frame_bytes=max_delta_frame_bytes;self.last_raw=[]
        self.records={};self.payload={};self.frames=[]
        self._record_json_bytes=0;self._frame_json_bytes=0;self._payload_bytes=0
    @property
    def metadata_size(self):
        # JSON arrays contribute element bytes and one comma between elements.
        return len(js(dict(records=[],frames=[])))+self._record_json_bytes+self._frame_json_bytes
    @property
    def encoded_payload_bytes(self):return self._payload_bytes
    def append(self,tree):
        if len(self.frames)>=self.max_frames:raise ValueError("tree history frame budget")
        records=self.records.copy();payload=self.payload.copy();local={};keys=[];storage_owners={};current_raw=[];current_bytes=0;nodes=0
        record_json_bytes=self._record_json_bytes;payload_bytes=self._payload_bytes
        def encode(v,depth=0):
            nonlocal current_bytes,nodes,record_json_bytes,payload_bytes
            nodes+=1
            if nodes>self.max_nodes or depth>self.max_tree_depth:raise ValueError("tensor tree frame structure budget")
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
                    if len(records)>=self.max_records:raise ValueError("tensor record budget")
                    if self.payload_codec_search and self.compress:
                        codec,p=choose_payload(raw,v.element_size(),is_bool=v.dtype==torch.bool,search=True)
                    else:
                        p=zlib.compress(raw) if self.compress else raw;codec="zlib" if len(p)<len(raw) else "raw";p=p if codec=="zlib" else raw
                    ref=None
                    if self.max_delta_depth and i<len(self.last_raw):
                        previous=self.last_raw[i]
                        pk,pr=previous
                        prev=records[pk];dep=prev.get("depth",0)+1
                        if prev["dtype"]==str(v.dtype) and prev["shape"]==list(v.shape) and len(pr)==len(raw) and dep<=self.max_delta_depth and len(raw)>=128:
                            d=zlib.compress(xor(raw,pr))
                            # Conservatively include the complete reference tag
                            # and depth metadata; never select marginal payload-only wins.
                            if len(d)+len(pk)+30<len(p):
                                codec,p,ref="xor_ref",d,pk
                    records[key]=dict(key=key,dtype=str(v.dtype),shape=list(v.shape),raw_bytes=len(raw),payload_bytes=len(p),codec=codec,sha256=sha(raw))
                    if ref is not None:records[key].update(ref=ref,depth=records[ref].get("depth",0)+1)
                    payload[key]=p
                    record_json_bytes+=len(js(records[key]))+int(len(records)>1)
                    payload_bytes+=len(p)
                if self.max_delta_depth:
                    current_bytes+=len(raw)
                    if current_bytes>self.max_delta_frame_bytes:raise ValueError("tensor delta frame budget")
                    current_raw.append((key,raw))
                return ["t",i]
            if type(v) is dict:return ["d",[[primitive(k),encode(x,depth+1)] for k,x in v.items()]]
            if type(v) is list:return ["l",[encode(x,depth+1) for x in v]]
            if type(v) is tuple:return ["q",[encode(x,depth+1) for x in v]]
            return primitive(v)
        frame=dict(tree=encode(tree),local_keys=keys,sha256=data_sha256(tree))
        frames=self.frames+[frame]
        frame_json_bytes=self._frame_json_bytes+len(js(frame))+int(bool(self.frames))
        meta_size=len(js(dict(records=[],frames=[])))+record_json_bytes+frame_json_bytes
        if meta_size>self.max_metadata_bytes:raise ValueError("tree history total budget")
        upper=HEADER.size+meta_size+payload_bytes
        if upper>self.max_bytes:
            if not self.compress_metadata:raise ValueError("tree history total budget")
            meta=js(dict(records=list(records.values()),frames=frames))
            if len(meta)!=meta_size:raise ValueError("tree history metadata accounting")
            if len(metadata_bytes(meta,True))+payload_bytes>self.max_bytes:raise ValueError("tree history total budget")
        # A non-expanding optional metadata codec cannot breach an accepted raw
        # bound. All bytes/count checks precede mutation; seal checks the totals.
        self.records=records;self.payload=payload;self.frames=frames;self.last_raw=current_raw
        self._record_json_bytes=record_json_bytes;self._frame_json_bytes=frame_json_bytes;self._payload_bytes=payload_bytes
        return dict(frames=len(frames),unique_tensors=len(records),frame_local_tensors=len(keys))
    def pack(self):
        if not self.frames:raise ValueError("empty tree history")
        meta=js(dict(records=list(self.records.values()),frames=self.frames))
        if len(meta)!=self.metadata_size or len(meta)>self.max_metadata_bytes or sum(map(len,self.payload.values()))!=self._payload_bytes:raise ValueError("tree history metadata accounting")
        encoded=metadata_bytes(meta,self.compress_metadata)
        if len(encoded)+self._payload_bytes>self.max_bytes:raise ValueError("tree history total budget")
        return encoded+b"".join(self.payload[k] for k in self.records)

class TensorTreeHistoryReader:
    def __init__(self,blob,expected_sha256,*,max_bytes=64*1024*1024,max_decoded_bytes=64*1024*1024,max_frames=1024,max_metadata_bytes=64*1024*1024,max_delta_depth=32,max_decode_work_bytes=None,max_tree_depth=128,max_nodes=100_000,max_records=100_000):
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
        try:m=json.loads(raw)
        except (ValueError,TypeError,RecursionError) as exc:raise ValueError("invalid bounded history metadata") from exc
        if type(m) is not dict or type(m.get("records")) is not list:raise ValueError("invalid history schema")
        if any(type(q) is not int or q<1 for q in (max_tree_depth,max_nodes,max_records)) or max_tree_depth>256 or len(m["records"])>max_records:raise ValueError("tensor tree structure budget")
        self.max_tree_depth=max_tree_depth;self.max_nodes=max_nodes
        self.records={};self.blob=blob;self.max_decoded_bytes=max_decoded_bytes
        if type(max_delta_depth) is not int or not 0<=max_delta_depth<=32:raise ValueError("delta decode depth")
        if max_decode_work_bytes is None:max_decode_work_bytes=max_decoded_bytes*4
        if type(max_decode_work_bytes) is not int or max_decode_work_bytes<1:raise ValueError("delta decode work budget")
        self.max_decode_work_bytes=max_decode_work_bytes
        if type(m.get("frames")) is not list or not 1<=len(m["frames"])<=max_frames:raise ValueError("tree history frame count")
        for r in m["records"]:
            if type(r) is not dict or not {"key","dtype","shape","raw_bytes","payload_bytes","codec","sha256"}<=set(r):raise ValueError("invalid tensor record schema")
            key=r["key"];dtype=r["dtype"];shape=r["shape"];raw=r["raw_bytes"];p=r["payload_bytes"]
            if type(key) is not str or len(key)!=64 or any(c not in "0123456789abcdef" for c in key) or key in self.records or dtype not in TYPES or type(shape) is not list or any(type(v) is not int or v<0 for v in shape) or len(shape)>16:raise ValueError("invalid tensor metadata")
            if type(raw) is not int or raw!=math.prod(shape)*torch.empty((),dtype=TYPES[dtype]).element_size() or raw>max_decoded_bytes or type(p) is not int or p<0 or pos+p>len(blob) or r["codec"] not in (*CODECS,"xor_ref"):raise ValueError("invalid tensor payload")
            if r["codec"]=="xor_ref":
                ref=r.get("ref");depth=r.get("depth")
                if type(ref) is not str or ref not in self.records:raise ValueError("unknown or forward tensor delta ref")
                previous=self.records[ref][0]
                if previous["dtype"]!=dtype or previous["shape"]!=shape or type(depth) is not int or depth!=previous.get("depth",0)+1 or depth>max_delta_depth or raw<1:raise ValueError("tensor delta reference geometry/depth")
            elif "ref" in r or "depth" in r:raise ValueError("noncanonical tensor delta metadata")
            self.records[key]=(r,pos);pos+=p
        if pos!=len(blob):raise ValueError("tree history trailing bytes")
        self.frames=m["frames"]
    def frame(self,index,*,payload_memo_bytes=0,return_stats=False):
        if type(index) is not int or not 0<=index<len(self.frames):raise ValueError("history frame index")
        # Only the explicit frozen index uses the immutable counterparts of
        # validated JSON dict/list objects; ordinary readers are unchanged.
        frozen=getattr(self,"_frozen_index",False)
        if (type(payload_memo_bytes) is not int or not 0<=payload_memo_bytes<=min(MAX_PAYLOAD_MEMO_BYTES,self.max_decoded_bytes)
            or payload_memo_bytes and not frozen or type(return_stats) is not bool):raise ValueError("tensor payload memo budget/immutable index")
        mapping_type=MappingProxyType if frozen else dict
        sequence_type=tuple if frozen else list
        f=self.frames[index]
        if type(f) is not mapping_type or not {"local_keys","tree","sha256"}<=set(f):raise ValueError("invalid tensor frame schema")
        local=f["local_keys"];cache={};decoded=0;work=0;nodes=0
        # Local to this one frame. It retains only verified immutable raw
        # bytes and their logical recursive cost, never mutable tensor slots.
        memo={} if payload_memo_bytes else None;memo_bytes=0;hits=0;physical_work=0;physical_visits=0
        if type(local) is not sequence_type or len(local)>self.max_nodes:raise ValueError("local tensor inventory")
        def payload(key):
            nonlocal work,memo_bytes,hits,physical_work,physical_visits
            r,pos=self.records[key];n=r["raw_bytes"];before=work
            work+=n
            if work>self.max_decode_work_bytes:raise ValueError("tensor delta decode work budget")
            if memo is not None and key in memo:
                raw,logical=memo[key]
                # Charge the entire otherwise-traversed chain, not merely
                # the repeated root. A hit never relaxes the logical budget.
                work+=logical-n
                if work>self.max_decode_work_bytes:raise ValueError("tensor delta decode work budget")
                if return_stats:hits+=1
                return raw
            if return_stats:physical_work+=n;physical_visits+=1
            item=torch.empty((),dtype=TYPES[r["dtype"]]).element_size()
            p=self.blob[pos:pos+r["payload_bytes"]]
            if r["codec"]=="xor_ref":raw=xor(decompress(p,n,self.max_decode_work_bytes),payload(r["ref"]))
            else:raw=decode_payload(r["codec"],p,n,item,is_bool=r["dtype"]=="torch.bool",max_bytes=self.max_decoded_bytes)
            if type(raw) is not bytes or len(raw)!=n or sha(raw)!=r["sha256"]:raise ValueError("tensor payload mismatch")
            if memo is not None and 0<n<=payload_memo_bytes-memo_bytes and len(memo)<MAX_PAYLOAD_MEMO_ENTRIES:
                memo[key]=(raw,work-before);memo_bytes+=n
            return raw
        def decode(z,depth=0):
            nonlocal decoded,nodes
            nodes+=1
            if nodes>self.max_nodes or depth>self.max_tree_depth or type(z) is not sequence_type or len(z)!=2:raise ValueError("tensor tree decoded structure budget")
            kind,v=z
            if kind=="t":
                if type(v) is not int or not 0<=v<len(local):raise ValueError("invalid local tensor reference")
                if v not in cache:
                    entry=local[v]
                    if type(entry) is str:key=entry;stride=None # compatibility with logical-contiguous historical format
                    elif type(entry) is sequence_type and len(entry)==2:key,stride=entry
                    else:raise ValueError("invalid tensor layout ref")
                    r,pos=self.records[key];n=r["raw_bytes"];shape=r["shape"];item=torch.empty((),dtype=TYPES[r["dtype"]]).element_size()
                    if stride is not None and (type(stride) is not sequence_type or len(stride)!=len(shape) or any(type(i) is not int or i<0 for i in stride)):raise ValueError("invalid tensor stride")
                    span=(1+sum((m-1)*s for m,s in zip(shape,stride,strict=True)))*item if stride is not None and math.prod(shape)>0 else n
                    decoded+=max(n,span)
                    if decoded>self.max_decoded_bytes:raise ValueError("frame tensor decode budget")
                    raw=payload(key)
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
                    d[key]=decode(x,depth+1)
                return d
            if kind in ("l","q"):
                a=[decode(x,depth+1) for x in v];return a if kind=="l" else tuple(a)
            return unprimitive(z)
        out=decode(f["tree"])
        if data_sha256(out)!=f["sha256"]:raise ValueError("native runtime tree hash mismatch")
        if return_stats:return out,dict(logical_work_bytes=work,physical_payload_work_bytes=physical_work,physical_payload_visits=physical_visits,memo_hits=hits,memo_retained_bytes=memo_bytes,memo_entries=len(memo or {}))
        return out
