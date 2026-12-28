"""Bounded-memory exact native PyTorch ZIP trajectory archive transport.

Streams actual storage/gap bytes; no pickle deserialization, no archive path
extraction. Content SHA identities permit exact copies despite shifted members.
"""
from __future__ import annotations
import hashlib,os,struct,tempfile,zipfile,zlib
from pathlib import Path
import numpy as np

_MAGIC=b"CAMSTRM1"
_TYPED_MAGIC=b"CAMSTRM2"
_HEADER=struct.Struct("<8sQQI32s32s")
_RECORD=struct.Struct("<BIIQ")
_LIMIT=8*1024**3
_CHUNK_MIN=64*1024
_CHUNK_MAX=4*1024**2
_MAX_RECORDS=262144
_MAX_MEMBERS=100000

def _sha_file(path,limit=_LIMIT+_MAX_RECORDS*_RECORD.size+_HEADER.size):
    if not 1<=Path(path).stat().st_size<=limit:raise ValueError("File exceeds bounded streaming size")
    h=hashlib.sha256();n=0
    with Path(path).open("rb") as f:
        while b:=f.read(1<<20):
            h.update(b);n+=len(b)
            if n>limit:raise ValueError("Source exceeded bounded streaming size")
    return n,h.digest()

def _read_at(f,off,n):
    f.seek(off);b=f.read(n)
    if len(b)!=n:raise ValueError("Exact bounded archive extent unavailable")
    return b

def _members(path,size,chunk):
    out={};ranges=[]
    with zipfile.ZipFile(path) as z,Path(path).open("rb") as f:
        if len(z.infolist())>_MAX_MEMBERS:raise ValueError("Bounded native archive members")
        for info in z.infolist():
            if info.compress_type!=zipfile.ZIP_STORED or info.flag_bits&1 or info.is_dir() or info.file_size!=info.compress_size:
                raise ValueError("Only ordinary stored native ZIP members")
            name=info.filename.split("/",1)
            if len(name)!=2 or not name[1] or name[1] in out:raise ValueError("Ambiguous native member path")
            h=info.header_offset
            if h<0 or h+30>size:raise ValueError("Invalid local ZIP header extent")
            header=_read_at(f,h,30)
            if header[:4]!=b"PK\x03\x04":raise ValueError("Invalid native ZIP header")
            nl,xl=struct.unpack_from("<HH",header,26);start=h+30+nl+xl;end=start+info.file_size
            if end>size:raise ValueError("Invalid native storage CRC extent")
            crc=0
            for off in range(start,end,chunk):crc=zlib.crc32(_read_at(f,off,min(chunk,end-off)),crc)
            if crc&0xffffffff!=info.CRC:raise ValueError("Native storage CRC mismatch")
            out[name[1]]=(start,end-start)
            if end>start:ranges.append((start,end,name[1]))
    ranges.sort()
    if not ranges or any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])):raise ValueError("Overlapping native archive extents")
    return out,ranges

def _chunks(ranges,size,chunk):
    cursor=0
    def split(start,end,name):
        for i,off in enumerate(range(start,end,chunk)):
            yield off,min(chunk,end-off),name,i
    for start,end,name in ranges:
        yield from split(cursor,start,None);yield from split(start,end,name);cursor=end
    yield from split(cursor,size,None)

def _signatures(raw):
    # Two deterministic disjoint sparse signatures. Used only to shortlist
    # candidate references, never as content identity.
    v=np.frombuffer(raw,dtype=np.uint8)
    idx=np.linspace(0,len(v)-1,num=min(len(v),64),dtype=np.int64)
    sample=v[idx]
    return (hashlib.blake2s(sample[0::2].tobytes(),digest_size=8).digest(),
            hashlib.blake2s(sample[1::2].tobytes(),digest_size=8).digest())

def _xor(a,b):
    if len(a)!=len(b):raise ValueError("Exact reference extent required")
    return np.bitwise_xor(np.frombuffer(a,dtype=np.uint8),np.frombuffer(b,dtype=np.uint8)).tobytes()

def _plane(raw):
    if len(raw)%4:raise ValueError("Invalid byteplane extent")
    return np.frombuffer(raw,dtype=np.uint8).reshape(-1,4).T.copy().tobytes()

def _unplane(raw):
    if len(raw)%4:raise ValueError("Invalid byteplane extent")
    return np.frombuffer(raw,dtype=np.uint8).reshape(4,-1).T.copy().tobytes()

def _inflate(data,n):
    d=zlib.decompressobj()
    try:out=d.decompress(data,n+1)
    except zlib.error as exc:raise ValueError("Invalid streaming compressed extent") from exc
    if len(out)!=n or not d.eof or d.unconsumed_tail or d.unused_data:raise ValueError("Bounded stream extent mismatch")
    return out

def _exclusive_temp(path):
    path=Path(path);fd,tmp=tempfile.mkstemp(prefix=".cam-stream-",dir=path.parent)
    return fd,tmp,path

def create_stream_delta(reference_path,target_path,delta_path,*,chunk_size=1<<20,max_size=_LIMIT,adjacent_refs=False,
                        reference_attestation=None,target_attestation=None):
    if (type(chunk_size) is not int or not _CHUNK_MIN<=chunk_size<=_CHUNK_MAX or type(max_size) is not int or not 1<=max_size<=_LIMIT or type(adjacent_refs) is not bool):
        raise ValueError("Explicit bounded stream geometry")
    bsize,bsha=_sha_file(reference_path);tsize,tsha=_sha_file(target_path)
    if not 1<=bsize<=max_size or not 1<=tsize<=max_size:raise ValueError("Native checkpoint exceeds streaming bound")
    _,branges=_members(reference_path,bsize,chunk_size);_,tranges=_members(target_path,tsize,chunk_size)
    typed=reference_attestation is not None or target_attestation is not None
    if typed:
        from .cam_typed_checkpoint import TypedStorageAttestation
        from .cam_ordered_words import ordered_residual
        if (type(reference_attestation) is not TypedStorageAttestation or type(target_attestation) is not TypedStorageAttestation
            or reference_attestation.file_sha256!=bsha.hex() or target_attestation.file_sha256!=tsha.hex() or chunk_size%4):
            raise ValueError("Exact source-bound typed storage attestations required")
    exact={};by_id={};similar={};reference_widths={}
    with Path(reference_path).open("rb") as bf:
        for i,(off,n,name,pos) in enumerate(_chunks(branges,bsize,chunk_size)):
            if i>=_MAX_RECORDS:raise ValueError("Bounded reference chunk count")
            if name is None:continue
            raw=_read_at(bf,off,n);exact.setdefault((n,hashlib.sha256(raw).digest()),off);by_id[(name,pos,n)]=off
            if typed:
                width=reference_attestation.members.get(name)
                if width in (2,4):reference_widths[off]=width
            for k,signature in enumerate(_signatures(raw)):
                offsets=similar.setdefault((n,k,signature),[])
                if len(offsets)<2:offsets.append(off)
    stats={};count=0;fd,tmp,path=_exclusive_temp(delta_path)
    try:
        with os.fdopen(fd,"wb") as out,Path(reference_path).open("rb") as bf,Path(target_path).open("rb") as tf:
            out.write(_HEADER.pack(_TYPED_MAGIC if typed else _MAGIC,bsize,tsize,chunk_size,bsha,tsha))
            for off,n,name,pos in _chunks(tranges,tsize,chunk_size):
                count+=1
                if count>_MAX_RECORDS:raise ValueError("Bounded target record count")
                raw=_read_at(tf,off,n);match=exact.get((n,hashlib.sha256(raw).digest())) if name is not None else None
                if match is not None:
                    # SHA+length identity; double check raw bytes before copy.
                    if _read_at(bf,match,n)!=raw:raise RuntimeError("Reference content digest collision")
                    mode,ref,payload=0,match,b""
                else:
                    choices=[(1,0,raw),(2,0,zlib.compress(raw,6))]
                    if name is not None and n%4==0:choices.append((4,0,zlib.compress(_plane(raw),6)))
                    refs=[];ref=by_id.get((name,pos,n))
                    if ref is not None:refs.append(ref)
                    if name is not None:
                        for k,signature in enumerate(_signatures(raw)):
                            for candidate in similar.get((n,k,signature),()):
                                if candidate not in refs and len(refs)<3:refs.append(candidate)
                    # Torch numbered storage members can shift when a
                    # new tensor is inserted. Adjacent ID/position/extent
                    # is only a bounded candidate heuristic, never identity.
                    # Append without replacing prior candidates.
                    if adjacent_refs and name is not None and name.startswith("data/") and name[5:].isdigit():
                        storage=int(name[5:])
                        for nearby in (storage-1,storage+1):
                            candidate=by_id.get((f"data/{nearby}",pos,n))
                            if candidate is not None and candidate not in refs and len(refs)<3:refs.append(candidate)
                    for ref in refs:
                        prior=_read_at(bf,ref,n);diff=_xor(raw,prior);choices.append((3,ref,zlib.compress(diff,6)))
                        if n%4==0:choices.append((5,ref,zlib.compress(_plane(diff),6)))
                        if typed:
                            width=target_attestation.members.get(name)
                            if width in (2,4) and reference_widths.get(ref)==width and n%width==0:
                                choices.append((6 if width==2 else 7,ref,zlib.compress(ordered_residual(raw,prior,width),6)))
                    mode,ref,payload=min(choices,key=lambda v:len(v[2]))
                out.write(_RECORD.pack(mode,n,len(payload),ref));out.write(payload)
                row=stats.setdefault(str(mode),dict(records=0,logical_bytes=0,payload_bytes=0));row["records"]+=1;row["logical_bytes"]+=n;row["payload_bytes"]+=len(payload)
            out.flush();os.fsync(out.fileno())
        # Recheck source files against initial streaming hashes before
        # publishing, thereby rejecting concurrent checkpoint edits.
        if _sha_file(reference_path)!=(bsize,bsha) or _sha_file(target_path)!=(tsize,tsha):raise RuntimeError("Native source archive changed during streaming encode")
        n,digest=_sha_file(tmp);os.link(tmp,path)
        return dict(base_bytes=bsize,target_bytes=tsize,archive_bytes=n,base_sha256=bsha.hex(),target_sha256=tsha.hex(),archive_sha256=digest.hex(),
            chunk_size=chunk_size,adjacent_refs=adjacent_refs,records=count,index_entries=len(exact),signature_buckets=len(similar),by_mode=stats)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def reconstruct_stream_delta(reference_path,delta_path,target_path,*,trusted_base_sha256,trusted_target_sha256,trusted_delta_sha256,max_size=_LIMIT):
    if type(max_size) is not int or not 1<=max_size<=_LIMIT:raise ValueError("Bounded target size")
    bsize,bsha=_sha_file(reference_path);dsize,dsha=_sha_file(delta_path)
    if bsha.hex()!=trusted_base_sha256 or dsha.hex()!=trusted_delta_sha256 or not 1<=bsize<=max_size or not _HEADER.size<dsize<=max_size+_MAX_RECORDS*_RECORD.size+_HEADER.size:
        raise ValueError("External streaming reference/archive SHA or size mismatch")
    fd,tmp,path=_exclusive_temp(target_path)
    try:
        with os.fdopen(fd,"wb") as out,Path(reference_path).open("rb") as bf,Path(delta_path).open("rb") as df:
            header=df.read(_HEADER.size)
            if len(header)!=_HEADER.size:raise ValueError("Invalid streaming archive header")
            magic,bs,ts,chunk,base_pin,target_pin=_HEADER.unpack(header)
            if magic not in (_MAGIC,_TYPED_MAGIC) or bs!=bsize or base_pin!=bsha or target_pin.hex()!=trusted_target_sha256 or not 1<=ts<=max_size or not _CHUNK_MIN<=chunk<=_CHUNK_MAX:
                raise ValueError("Invalid trusted streaming archive geometry")
            cursor=0;count=0;digest=hashlib.sha256()
            while cursor<ts:
                meta=df.read(_RECORD.size);count+=1
                if len(meta)!=_RECORD.size or count>_MAX_RECORDS:raise ValueError("Invalid bounded streaming record")
                mode,n,pn,ref=_RECORD.unpack(meta)
                if mode not in range(8 if magic==_TYPED_MAGIC else 6) or not 1<=n<=min(chunk,ts-cursor) or not 0<=pn<=n:
                    raise ValueError("Invalid record source or payload extent")
                if mode in (0,3,5,6,7):
                    if ref>bsize-n or n>bsize:raise ValueError("Invalid reference extent")
                elif ref!=0:raise ValueError("Unexpected streaming reference")
                data=df.read(pn)
                if len(data)!=pn:raise ValueError("Truncated streaming archive")
                if mode==0:
                    if pn:raise ValueError("Copy carries unexpected payload")
                    raw=_read_at(bf,ref,n)
                elif mode==1:
                    if pn!=n:raise ValueError("Raw record length mismatch")
                    raw=data
                else:
                    raw=_inflate(data,n)
                    if mode in (4,5):raw=_unplane(raw)
                    if mode in (3,5):raw=_xor(raw,_read_at(bf,ref,n))
                    if mode in (6,7):
                        from .cam_ordered_words import restore_ordered
                        raw=restore_ordered(raw,_read_at(bf,ref,n),2 if mode==6 else 4)
                out.write(raw);digest.update(raw);cursor+=n
            if df.read(1) or cursor!=ts or digest.digest()!=target_pin:raise ValueError("Exact streaming target SHA mismatch")
            out.flush();os.fsync(out.fileno())
        if _sha_file(reference_path)!=(bsize,bsha) or _sha_file(delta_path)!=(dsize,dsha):raise RuntimeError("Streaming source changed during decode")
        os.link(tmp,path)
        return dict(bytes=ts,sha256=target_pin.hex(),records=count,chunk_size=chunk)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
