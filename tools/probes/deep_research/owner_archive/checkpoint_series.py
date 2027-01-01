"""Research-only bounded exact XOR checkpoint series with authenticated keyframes."""
from __future__ import annotations
import hashlib,json,struct,zlib
import numpy as np
HEADER=struct.Struct("<8sI");MAGIC=b"LANECS01"
def sha(blob):return hashlib.sha256(blob).hexdigest()
def xor(a,b):
    if len(a)!=len(b):raise ValueError("delta size mismatch")
    return np.bitwise_xor(np.frombuffer(a,dtype="u1"),np.frombuffer(b,dtype="u1")).tobytes()
def resize_reference(blob,n):
    return blob[:n]+b"\0"*max(0,n-len(blob))
def shuffle4(blob):
    n=len(blob)//4*4
    return np.frombuffer(blob[:n],dtype="u1").reshape(-1,4).T.copy().tobytes()+blob[n:]
def unshuffle4(blob):
    n=len(blob)//4*4
    return np.frombuffer(blob[:n],dtype="u1").reshape(4,-1).T.copy().tobytes()+blob[n:]
def modular_delta(a,b,*,inverse=False):
    if len(a)!=len(b):raise ValueError("delta size mismatch")
    n=len(a)//4*4
    x=np.frombuffer(a[:n],dtype="<u4");y=np.frombuffer(b[:n],dtype="<u4")
    # Unsigned fixed-width modular word difference/addition, no float rounding.
    z=(x+y if inverse else x-y).astype("<u4",copy=False).tobytes()
    return z+xor(a[n:],b[n:])
def decompress(payload,n,max_bytes):
    if type(n) is not int or not 1<=n<=max_bytes:raise ValueError("frame decode budget")
    d=zlib.decompressobj()
    try:out=d.decompress(payload,n+1)
    except zlib.error as exc:raise ValueError("invalid compressed frame") from exc
    if len(out)!=n or not d.eof or d.unconsumed_tail or d.unused_data:raise ValueError("invalid bounded compressed frame")
    return out
class CheckpointSeries:
    def __init__(self,max_depth=3,max_frames=1024,max_frame_bytes=64*1024*1024,max_series_bytes=64*1024*1024,advanced_transforms=False,variable_delta=False):
        if type(max_depth) is not int or not 0<=max_depth<=32 or type(max_frames) is not int or max_frames<1 or type(max_frame_bytes) is not int or max_frame_bytes<1 or type(max_series_bytes) is not int or max_series_bytes<1:raise ValueError("invalid series budget")
        self.max_depth=max_depth;self.max_frames=max_frames;self.max_frame_bytes=max_frame_bytes;self.records=[];self.payload=[];self.previous=None;self.depth=0;self._record_json_bytes=0;self.max_series_bytes=max_series_bytes;self.stored_bytes=0;self.advanced_transforms=bool(advanced_transforms);self.variable_delta=bool(variable_delta)
    @property
    def metadata_size(self):
        return len(json.dumps(dict(max_depth=self.max_depth,records=[]),separators=(",",":"),sort_keys=True,allow_nan=False).encode())+self._record_json_bytes
    def append(self,blob):
        if type(blob) is not bytes or not 1<=len(blob)<=self.max_frame_bytes or len(self.records)>=self.max_frames:raise ValueError("checkpoint frame budget")
        full=zlib.compress(blob);choices=[("key",full)]
        if self.advanced_transforms:choices.append(("key_shuffle",zlib.compress(shuffle4(blob))))
        if self.previous is not None and (len(blob)==len(self.previous) or self.variable_delta) and self.depth<self.max_depth:
            resized=len(blob)!=len(self.previous);ref=resize_reference(self.previous,len(blob)) if resized else self.previous
            suffix="_resize" if resized else ""
            diff=xor(blob,ref);choices.append(("xor"+suffix,zlib.compress(diff)))
            if self.advanced_transforms:
                residual=modular_delta(blob,ref)
                choices.extend((("xor"+suffix+"_shuffle",zlib.compress(shuffle4(diff))),("sub"+suffix,zlib.compress(residual)),("sub"+suffix+"_shuffle",zlib.compress(shuffle4(residual)))))
        mode,p=min(choices,key=lambda pair:len(pair[1]))
        depth=0 if mode.startswith("key") else self.depth+1
        record=dict(mode=mode,raw_bytes=len(blob),payload_bytes=len(p),sha256=sha(blob),depth=depth)
        # Exact encoded metadata size plus cumulative payload, fail before mutation.
        added=len(json.dumps(record,separators=(",",":"),sort_keys=True,allow_nan=False).encode())+int(bool(self.records))
        if HEADER.size+self.metadata_size+added+self.stored_bytes+len(p)>self.max_series_bytes:raise ValueError("series total budget")
        self.depth=depth;self.records.append(record);self.stored_bytes+=len(p);self._record_json_bytes+=added
        self.payload.append(p);self.previous=blob
        return dict(mode=mode,depth=self.depth,raw_bytes=len(blob),payload_bytes=len(p),independent_zlib_bytes=len(full))
    def pack(self):
        if not self.records:raise ValueError("empty series")
        raw=json.dumps(dict(max_depth=self.max_depth,records=self.records),separators=(",",":"),sort_keys=True,allow_nan=False).encode()
        if len(raw)!=self.metadata_size or sum(map(len,self.payload))!=self.stored_bytes:raise ValueError("series metadata accounting")
        if HEADER.size+len(raw)+self.stored_bytes>self.max_series_bytes:raise ValueError("series total budget")
        return HEADER.pack(MAGIC,len(raw))+raw+b"".join(self.payload)
class CheckpointSeriesReader:
    def __init__(self,blob,expected_sha256,*,max_bytes=64*1024*1024,max_frames=1024,max_frame_bytes=64*1024*1024,max_depth=32):
        if type(blob) is not bytes or len(blob)>max_bytes or len(blob)<HEADER.size or sha(blob)!=expected_sha256:raise ValueError("series integrity")
        magic,n=HEADER.unpack_from(blob)
        if magic!=MAGIC or n>len(blob)-HEADER.size:raise ValueError("series header")
        try:m=json.loads(blob[HEADER.size:HEADER.size+n])
        except (ValueError,TypeError) as e:raise ValueError("series metadata") from e
        records=m.get("records");limit=m.get("max_depth")
        if type(records) is not list or not 1<=len(records)<=max_frames or type(limit) is not int or not 0<=limit<=max_depth:raise ValueError("series metadata budget")
        pos=HEADER.size+n;self.entries=[];depth=0;last=None
        for r in records:
            mode=r.get("mode");raw=r.get("raw_bytes");size=r.get("payload_bytes");digest=r.get("sha256")
            if mode not in ("key","key_shuffle","xor","xor_shuffle","sub","sub_shuffle","xor_resize","xor_resize_shuffle","sub_resize","sub_resize_shuffle") or type(raw) is not int or not 1<=raw<=max_frame_bytes or type(size) is not int or size<1 or pos+size>len(blob) or type(digest) is not str or len(digest)!=64:
                raise ValueError("invalid series entry")
            if not mode.startswith("key"):
                if last is None or ("_resize" not in mode and last!=raw) or ("_resize" in mode and last==raw):raise ValueError("invalid delta predecessor")
                depth+=1
            else:depth=0
            if depth>limit or r.get("depth")!=depth:raise ValueError("chain depth")
            self.entries.append((mode,raw,pos,size,digest,depth));pos+=size;last=raw
        if pos!=len(blob):raise ValueError("series trailing payload")
        self.blob=blob;self.max_frame_bytes=max_frame_bytes
    def frame(self,index):
        if type(index) is not int or not 0<=index<len(self.entries):raise ValueError("invalid frame index")
        begin=index-self.entries[index][-1];prior=None
        for mode,raw,pos,size,digest,_ in self.entries[begin:index+1]:
            v=decompress(self.blob[pos:pos+size],raw,self.max_frame_bytes)
            if mode.endswith("_shuffle"):v=unshuffle4(v)
            if mode.startswith("key"):prior=v
            else:
                ref=resize_reference(prior,raw) if "_resize" in mode else prior
                prior=xor(ref,v) if mode.startswith("xor") else modular_delta(v,ref,inverse=True)
            if sha(prior)!=digest:raise ValueError("actual frame digest mismatch")
        return prior
