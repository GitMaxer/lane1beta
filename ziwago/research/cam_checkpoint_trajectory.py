"""Bounded reference-conditioned exact PyTorch ZIP checkpoint archive delta.

The reconstructed file is byte-identical to the source native checkpoint;
the regular weights-only native loader is still the sole state receiver.
No pickle deserialization, extracted ZIP paths or learned value conversions.
"""
from __future__ import annotations
import hashlib,io,json,os,struct,tempfile,zlib,zipfile
from pathlib import Path
import numpy as np

_MAGIC=b"CAMZIPD1"
_MAGIC2=b"CAMZIPD2"
_MAX=64*1024*1024
_MAX_HEADER=4*1024*1024
_MAX_SEGMENTS=32768

def _sha(data):return hashlib.sha256(data).hexdigest()

def _read_bounded(path):
    with Path(path).open("rb") as f:
        data=f.read(_MAX+1)
    if not 1<=len(data)<=_MAX:raise ValueError("Bounded nonempty native checkpoint extent")
    return data

def _members(raw):
    out={};ranges=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if len(z.infolist())>_MAX_SEGMENTS//2:raise ValueError("Too many native archive members")
        for info in z.infolist():
            if (info.compress_type!=zipfile.ZIP_STORED or info.flag_bits&1 or info.is_dir() or info.file_size!=info.compress_size):
                raise ValueError("Only ordinary uncompressed native ZIP checkpoint members")
            name=info.filename.split("/",1)
            if len(name)!=2 or name[1] in out or not name[1]:raise ValueError("Ambiguous native member path")
            h=info.header_offset
            if h<0 or h+30>len(raw) or raw[h:h+4]!=b"PK\x03\x04":raise ValueError("Invalid local ZIP header")
            nl,xl=struct.unpack_from("<HH",raw,h+26);start=h+30+nl+xl;end=start+info.file_size
            if end>len(raw) or start<h+30:raise ValueError("Invalid native storage extent")
            if zlib.crc32(raw[start:end])&0xffffffff!=info.CRC:raise ValueError("Native member CRC mismatch")
            out[name[1]]=(start,end-start)
            if end>start:ranges.append((start,end,name[1]))
    ranges.sort()
    if not ranges or any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])):raise ValueError("Invalid overlapping native ZIP members")
    return out,ranges

def _xor(a,b):
    if len(a)!=len(b):raise ValueError("Exact reference extent required")
    return np.bitwise_xor(np.frombuffer(a,dtype=np.uint8),np.frombuffer(b,dtype=np.uint8)).tobytes()

def encode_delta_v1(base,target):
    if type(base) is not bytes or type(target) is not bytes or not 1<=len(base)<=_MAX or not 1<=len(target)<=_MAX:
        raise ValueError("Bounded exact native archive byte sources")
    bm,_=_members(base);tm,ranges=_members(target)
    seg=[];payload=[];cursor=0
    def add(start,end,name=None):
        data=target[start:end];n=len(data)
        if not n:return
        coded=zlib.compress(data,level=6);mode="raw-zlib";ref=None
        if name in bm and bm[name][1]==n:
            off,_=bm[name];prior=base[off:off+n]
            if prior==data:mode="copy";ref=off;coded=b""
            else:
                delta=zlib.compress(_xor(data,prior),level=6)
                if len(delta)<len(coded):mode="xor-zlib";ref=off;coded=delta
        if mode=="raw-zlib" and len(coded)>=n:mode="raw";coded=data
        seg.append([n,mode,ref,len(coded)])
        payload.append(coded)
    for start,end,name in ranges:
        add(cursor,start);add(start,end,name);cursor=end
    add(cursor,len(target))
    if not 1<=len(seg)<=_MAX_SEGMENTS:raise ValueError("Bounded trajectory delta segment count")
    header=dict(base_sha256=_sha(base),target_sha256=_sha(target),base_bytes=len(base),target_bytes=len(target),segments=seg)
    meta=json.dumps(header,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    if len(meta)>_MAX_HEADER:raise ValueError("Bounded trajectory metadata")
    return _MAGIC+struct.pack("<I",len(meta))+meta+b"".join(payload)

def _inflate(data,n):
    d=zlib.decompressobj()
    try:out=d.decompress(data,n+1)
    except zlib.error as exc:raise ValueError("Invalid compressed trajectory segment") from exc
    if len(out)!=n or not d.eof or d.unconsumed_tail or d.unused_data:raise ValueError("Malformed bounded compressed extent")
    return out

def decode_delta_v1(base,archive,*,trusted_base_sha256,trusted_target_sha256,trusted_delta_sha256):
    if (type(base) is not bytes or type(archive) is not bytes or not 1<=len(base)<=_MAX
        or not 13<=len(archive)<=_MAX+_MAX_HEADER+12 or archive[:8]!=_MAGIC):
        raise ValueError("Bounded exact checkpoint delta receiver")
    if _sha(base)!=trusted_base_sha256 or _sha(archive)!=trusted_delta_sha256:
        raise ValueError("External reference or delta archive SHA mismatch")
    n=struct.unpack_from("<I",archive,8)[0]
    if not 1<=n<=_MAX_HEADER or 12+n>len(archive):raise ValueError("Invalid bounded trajectory header")
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError("Duplicate trajectory metadata field")
            d[k]=v
        return d
    h=json.loads(archive[12:12+n],object_pairs_hook=unique)
    if (type(h) is not dict or set(h)!={"base_sha256","target_sha256","base_bytes","target_bytes","segments"}
        or h["base_sha256"]!=trusted_base_sha256 or h["target_sha256"]!=trusted_target_sha256
        or type(h["base_bytes"]) is not int or h["base_bytes"]!=len(base) or type(h["target_bytes"]) is not int
        or not 1<=h["target_bytes"]<=_MAX or type(h["segments"]) is not list or not 1<=len(h["segments"])<=_MAX_SEGMENTS):
        raise ValueError("Invalid trusted native trajectory header")
    cursor=12+n;target=bytearray()
    for entry in h["segments"]:
        if type(entry) is not list or len(entry)!=4:raise ValueError("Invalid trajectory segment")
        m,mode,ref,clen=entry
        if (type(m) is not int or type(clen) is not int or not 1<=m<=h["target_bytes"]-len(target)
            or not 0<=clen<=len(archive)-cursor or mode not in ("copy","raw","raw-zlib","xor-zlib")):
            raise ValueError("Invalid bounded trajectory extent")
        if mode in ("copy","xor-zlib"):
            if type(ref) is not int or not 0<=ref<=len(base)-m:raise ValueError("Invalid reference extent")
            prior=base[ref:ref+m]
        elif ref is not None:raise ValueError("Unexpected trajectory reference")
        data=archive[cursor:cursor+clen];cursor+=clen
        if mode=="copy":
            if clen:raise ValueError("Copy segment carries unexpected data")
            out=prior
        elif mode=="raw":
            if clen!=m:raise ValueError("Raw segment length mismatch")
            out=data
        elif mode=="raw-zlib":out=_inflate(data,m)
        else:out=_xor(_inflate(data,m),prior)
        target.extend(out)
    if cursor!=len(archive) or len(target)!=h["target_bytes"] or _sha(target)!=trusted_target_sha256:
        raise ValueError("Exact reconstructed checkpoint SHA mismatch")
    return bytes(target)

def inspect_delta_v1(archive):
    if type(archive) is not bytes or not 13<=len(archive)<=_MAX+_MAX_HEADER+12 or archive[:8]!=_MAGIC:
        raise ValueError("Bounded native trajectory archive")
    n=struct.unpack_from("<I",archive,8)[0]
    if not 1<=n<=_MAX_HEADER or 12+n>len(archive):raise ValueError("Invalid trajectory metadata extent")
    h=json.loads(archive[12:12+n]);stats={}
    for size,mode,ref,encoded in h["segments"]:
        x=stats.setdefault(mode,dict(segments=0,logical_bytes=0,encoded_bytes=0));x["segments"]+=1;x["logical_bytes"]+=size;x["encoded_bytes"]+=encoded
    return dict(base_bytes=h["base_bytes"],target_bytes=h["target_bytes"],base_sha256=h["base_sha256"],target_sha256=h["target_sha256"],
        archive_sha256=_sha(archive),archive_bytes=len(archive),header_bytes=12+n,by_mode=stats)



def _plane(raw):
    if len(raw)%4:raise ValueError("Invalid byteplane extent")
    return np.frombuffer(raw,dtype=np.uint8).reshape(-1,4).T.copy().tobytes()

def _unplane(raw):
    if len(raw)%4:raise ValueError("Invalid byteplane extent")
    return np.frombuffer(raw,dtype=np.uint8).reshape(4,-1).T.copy().tobytes()


def _reference_index(base,bm):
    exact={};by_size={};sample_idx={}
    for name,(offset,n) in bm.items():
        if not n:continue
        raw=base[offset:offset+n];exact.setdefault((n,_sha(raw)),offset)
        idx=sample_idx.setdefault(n,np.linspace(0,n-1,num=min(n,96),dtype=np.int64))
        sample=np.frombuffer(raw,dtype=np.uint8)[idx].copy()
        by_size.setdefault(n,[]).append((name,offset,sample))
    return exact,by_size,sample_idx

def _candidate_refs(base,bm,index,name,data):
    if name is None:return [],None
    n=len(data);exact,by_size,idx=index
    match=exact.get((n,_sha(data)))
    if match is not None:return [],match
    if n not in by_size:return [],None
    signature=np.frombuffer(data,dtype=np.uint8)[idx[n]]
    # Whole-content identity is authoritative for copies; sample similarity
    # only ranks candidate XOR references, never claims identity.
    ordered=sorted(by_size[n],key=lambda x:(-int((x[2]==signature).sum()),x[1]))
    offsets=[]
    if name in bm and bm[name][1]==n:offsets.append(bm[name][0])
    for _,off,_ in ordered[:2]:
        if off not in offsets:offsets.append(off)
    return offsets,None

def _encode_shared(base,target,policy,parsed=None):
    if parsed is None:
        bm,_=_members(base);_,ranges=_members(target);index=_reference_index(base,bm)
    else:bm,ranges,index=parsed
    segments=[];blocks=[];cursor=0
    def add(start,end,name=None):
        data=target[start:end];n=len(data)
        if not n:return
        variants=[("raw-shared",None,data)]
        use_planes=policy in ("selected_planes","independent_planes")
        if use_planes and name is not None and n%4==0:variants.append(("raw-plane",None,_plane(data)))
        if policy!="independent_planes" and name is not None:
            refs,match=_candidate_refs(base,bm,index,name,data)
            if match is not None:variants=[("copy",match,b"")]
            elif refs:
                if policy=="xor_all":variants=[]
                for off in refs:
                    diff=_xor(data,base[off:off+n]);variants.append(("xor-shared",off,diff))
                    if use_planes and n%4==0:variants.append(("xor-plane",off,_plane(diff)))
        mode,ref,data=min(variants,key=lambda v:len(zlib.compress(v[2],6)))
        segments.append([n,mode,ref]);blocks.append(data)
    if policy=="independent":
        segments=[[len(target),"raw-shared",None]];blocks=[target]
    else:
        for start,end,name in ranges:
            add(cursor,start);add(start,end,name);cursor=end
        add(cursor,len(target))
    if not 1<=len(segments)<=_MAX_SEGMENTS:raise ValueError("Bounded shared archive segments")
    h=dict(base_sha256=_sha(base),target_sha256=_sha(target),base_bytes=len(base),target_bytes=len(target),
           policy=policy,segments=segments)
    raw=json.dumps(h,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    if not 1<=len(raw)<=_MAX_HEADER:raise ValueError("Bounded shared header")
    meta=zlib.compress(raw,6);body=zlib.compress(b"".join(blocks),6)
    return _MAGIC2+struct.pack("<II",len(raw),len(meta))+meta+body

def compare_delta_candidates(base,target):
    # Compare independently compressed reference segments, shared streams
    # with optional byteplanes, and an independent-body fallback.
    best=encode_delta_v1(base,target);sizes={"v1_segmented":len(best)}
    bm,_=_members(base);_,ranges=_members(target);index=_reference_index(base,bm)
    for policy in ("selected","xor_all","selected_planes","independent_planes","independent"):
        candidate=_encode_shared(base,target,policy,parsed=(bm,ranges,index));sizes[policy]=len(candidate)
        if len(candidate)<len(best):best=candidate
    return best,sizes

def encode_delta(base,target):
    return compare_delta_candidates(base,target)[0]

def _shared_header(archive):
    if not 17<=len(archive)<=_MAX+_MAX_HEADER+16 or archive[:8]!=_MAGIC2:raise ValueError("Bounded shared delta archive")
    n,c=struct.unpack_from("<II",archive,8)
    if not 1<=n<=_MAX_HEADER or not 1<=c<=_MAX_HEADER or 16+c>=len(archive):raise ValueError("Invalid shared header extent")
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError("Duplicate trajectory metadata field")
            d[k]=v
        return d
    h=json.loads(_inflate(archive[16:16+c],n),object_pairs_hook=unique)
    return h,16+c

def decode_delta(base,archive,*,trusted_base_sha256,trusted_target_sha256,trusted_delta_sha256):
    if type(archive) is bytes and archive[:8]==_MAGIC:
        return decode_delta_v1(base,archive,trusted_base_sha256=trusted_base_sha256,trusted_target_sha256=trusted_target_sha256,trusted_delta_sha256=trusted_delta_sha256)
    if type(base) is not bytes or type(archive) is not bytes or not 1<=len(base)<=_MAX or _sha(base)!=trusted_base_sha256 or _sha(archive)!=trusted_delta_sha256:
        raise ValueError("External reference or shared delta SHA mismatch")
    h,offset=_shared_header(archive)
    if (type(h) is not dict or set(h)!={"base_sha256","target_sha256","base_bytes","target_bytes","policy","segments"}
        or h["base_sha256"]!=trusted_base_sha256 or h["target_sha256"]!=trusted_target_sha256
        or type(h["base_bytes"]) is not int or h["base_bytes"]!=len(base) or type(h["target_bytes"]) is not int
        or not 1<=h["target_bytes"]<=_MAX or h["policy"] not in ("selected","xor_all","selected_planes","independent_planes","independent")
        or type(h["segments"]) is not list or not 1<=len(h["segments"])<=_MAX_SEGMENTS):
        raise ValueError("Invalid trusted shared trajectory header")
    total=body_size=0
    for seg in h["segments"]:
        if type(seg) is not list or len(seg)!=3:raise ValueError("Invalid shared segment")
        n,mode,ref=seg
        if type(n) is not int or not 1<=n<=h["target_bytes"]-total or mode not in ("copy","raw-shared","xor-shared","raw-plane","xor-plane"):
            raise ValueError("Invalid shared extent")
        if mode in ("copy","xor-shared","xor-plane"):
            if h["policy"] in ("independent","independent_planes"):raise ValueError("Unexpected reference in independent policy")
            if type(ref) is not int or not 0<=ref<=len(base)-n:raise ValueError("Invalid shared reference")
        elif ref is not None:raise ValueError("Unexpected shared reference")
        total+=n;body_size+=n if mode!="copy" else 0
    if total!=h["target_bytes"]:raise ValueError("Shared target extent differs")
    stream=_inflate(archive[offset:],body_size);cursor=0;target=bytearray()
    for n,mode,ref in h["segments"]:
        if mode=="copy":data=base[ref:ref+n]
        else:
            data=stream[cursor:cursor+n];cursor+=n
            if mode in ("raw-plane","xor-plane"):data=_unplane(data)
            if mode in ("xor-shared","xor-plane"):data=_xor(data,base[ref:ref+n])
        target.extend(data)
    if cursor!=body_size or len(target)!=h["target_bytes"] or _sha(target)!=trusted_target_sha256:
        raise ValueError("Exact shared reconstructed target SHA mismatch")
    return bytes(target)

def inspect_delta(archive):
    if type(archive) is bytes and archive[:8]==_MAGIC:
        out=inspect_delta_v1(archive);out["format"]="v1";out["policy"]="segmented";out["body_bytes"]=out["archive_bytes"]-out["header_bytes"];return out
    h,offset=_shared_header(archive);stats={}
    for n,mode,ref in h["segments"]:
        x=stats.setdefault(mode,dict(segments=0,logical_bytes=0,transformed_bytes=0));x["segments"]+=1;x["logical_bytes"]+=n;x["transformed_bytes"]+=n if mode!="copy" else 0
    return dict(format="v2",policy=h["policy"],base_bytes=h["base_bytes"],target_bytes=h["target_bytes"],base_sha256=h["base_sha256"],
        target_sha256=h["target_sha256"],archive_sha256=_sha(archive),archive_bytes=len(archive),header_bytes=offset,
        body_bytes=len(archive)-offset,by_mode=stats)

def _exclusive_write(path,data):
    # Publish only a complete verified archive; never overwrite existing
    # native files. Hard-link is atomic within this same-directory temporary.
    path=Path(path);fd,tmp=tempfile.mkstemp(prefix=".cam-trajectory-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def create_delta_file(reference_path,target_path,delta_path):
    base=_read_bounded(reference_path);target=_read_bounded(target_path)
    archive=encode_delta(base,target);_exclusive_write(delta_path,archive)
    return inspect_delta(archive)

def reconstruct_delta_file(reference_path,delta_path,target_path,*,trusted_base_sha256,trusted_target_sha256,trusted_delta_sha256):
    base=_read_bounded(reference_path)
    with Path(delta_path).open("rb") as f:archive=f.read(_MAX+_MAX_HEADER+13)
    rebuilt=decode_delta(base,archive,trusted_base_sha256=trusted_base_sha256,trusted_target_sha256=trusted_target_sha256,
                         trusted_delta_sha256=trusted_delta_sha256)
    _exclusive_write(target_path,rebuilt)
    return dict(bytes=len(rebuilt),sha256=_sha(rebuilt))
