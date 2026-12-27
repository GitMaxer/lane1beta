"""Offline byte-exact archive compression study; not a runtime checkpoint codec.

Only locally generated synthetic/native CPU fixtures are deserialized by the
study, using weights_only=True. The decoder returns bytes, never executes a
checkpoint. Full logical state and archive hashes are separate measurements.
"""
from __future__ import annotations
import argparse, hashlib, io, json, statistics, struct, time, zipfile, zlib
from pathlib import Path
import numpy as np
import torch

_HEADER=struct.Struct(">8sBQ32s32s")
_MAGIC=b"NL12ZIP\0"
_MODES={"key":0,"offset":1,"storage":2}
_LIMIT=128*1024*1024

def sha(raw): return hashlib.sha256(raw).digest()

def serialized(tree):
    stream=io.BytesIO()
    torch.save(tree,stream)
    return stream.getvalue()

def storage_ranges(raw):
    """Locate only stored tensor payloads using ZIP central/local metadata.
    Local headers and central directory are never modified.
    """
    ranges={}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for i in archive.infolist():
            parts=i.filename.split("/")
            if len(parts)!=3 or parts[-2]!="data" or not parts[-1].isdigit():
                continue
            if (i.compress_type!=zipfile.ZIP_STORED or i.flag_bits&1
                    or i.compress_size!=i.file_size or i.filename in ranges):
                raise ValueError("unexpected storage member")
            off=i.header_offset
            if off<0 or off+30>len(raw) or raw[off:off+4]!=b"PK\x03\x04":
                raise ValueError("invalid local header")
            name_len,extra_len=struct.unpack_from("<HH",raw,off+26)
            start=off+30+name_len+extra_len
            end=start+i.file_size
            if start>len(raw) or end>archive.start_dir:
                raise ValueError("out-of-range storage")
            if raw[off+30:off+30+name_len].decode("utf-8")!=i.filename:
                raise ValueError("mismatched local header")
            ranges[i.filename]=(start,end)
    ordered=sorted(ranges.values())
    if any(a[1]>b[0] for a,b in zip(ordered,ordered[1:])):
        raise ValueError("overlapping storage")
    return ranges

def xor_transform(target, base, mode):
    out=bytearray(target)
    if mode==1:
        n=min(len(base),len(out))
        np.bitwise_xor(np.frombuffer(out,dtype=np.uint8,count=n),
                       np.frombuffer(base,dtype=np.uint8,count=n),
                       out=np.frombuffer(out,dtype=np.uint8,count=n))
    elif mode==2:
        base_ranges=storage_ranges(base)
        for name,(start,end) in storage_ranges(target).items():
            old=base_ranges.get(name)
            if old is None or old[1]-old[0]!=end-start:
                continue
            view=np.frombuffer(out,dtype=np.uint8,count=end-start,offset=start)
            np.bitwise_xor(view,np.frombuffer(base,dtype=np.uint8,count=end-start,offset=old[0]),out=view)
    else: raise ValueError("invalid delta mode")
    return bytes(out)

def encode(raw,base=None,*,mode="key",level=1,limit=_LIMIT):
    if type(raw) is not bytes or len(raw)>limit: raise ValueError("invalid archive")
    m=_MODES[mode]
    if m and (type(base) is not bytes or len(base)>limit):
        raise ValueError("delta needs bounded base")
    payload=raw if m==0 else xor_transform(raw,base,m)
    return _HEADER.pack(_MAGIC,m,len(raw),sha(raw),sha(base) if m else bytes(32))+zlib.compress(payload,level)

def decode(packet,base=None,*,limit=_LIMIT):
    if type(packet) is not bytes or len(packet)<_HEADER.size:
        raise ValueError("incomplete frame")
    magic,m,n,goal,parent=_HEADER.unpack_from(packet)
    if magic!=_MAGIC or m not in _MODES.values() or n>limit:
        raise ValueError("invalid frame or output limit")
    if (m and (type(base) is not bytes or len(base)>limit or sha(base)!=parent)
            or (not m and parent!=bytes(32))):
        raise ValueError("incorrect base identity")
    obj=zlib.decompressobj()
    try: transformed=obj.decompress(packet[_HEADER.size:],n+1)
    except zlib.error as exc: raise ValueError("invalid compressed frame") from exc
    if len(transformed)!=n or not obj.eof or obj.unused_data or obj.unconsumed_tail:
        raise ValueError("wrong length, incomplete or trailing compressed stream")
    restored=transformed if not m else xor_transform(transformed,base,m)
    if sha(restored)!=goal: raise ValueError("archive SHA mismatch")
    return restored

def study(seed,zones,width):
    from test_scco_integration import reduced
    from ziwago.organism.trainer_handoff import data_sha256
    core=reduced(seed=seed,zones=zones,width=width)
    g=torch.Generator().manual_seed(seed+801)
    states=[]; bl=[]; sh=[]
    starts=[]; timings=[]
    try:
        # Capture every physical tick, including silent-input and sleep request.
        for step in range(7):
            if step:
                if step==4: core.chemistry.request_sleep()
                core.step(torch.zeros(64) if step in (2,5) else torch.randn(64,generator=g))
            stamp=time.process_time()
            tree=core.export_runtime_state()
            capture_ms=(time.process_time()-stamp)*1000
            stamp=time.process_time(); digest=data_sha256(tree); hash_ms=(time.process_time()-stamp)*1000
            stamp=time.process_time(); raw=serialized(tree); save_ms=(time.process_time()-stamp)*1000
            restored=torch.load(io.BytesIO(raw),weights_only=True,map_location="cpu")
            assert data_sha256(restored)==digest
            assert data_sha256(core.export_runtime_state())==digest
            states.append(tree); bl.append(raw); sh.append(digest)
            starts.append(core.chemistry.tick)
            timings.append(dict(capture_ms=capture_ms,hash_ms=hash_ms,save_ms=save_ms))
        result=[]
        for i,raw in enumerate(bl):
            base=bl[i-1] if i else None
            row=dict(tick=starts[i],raw_bytes=len(raw),archive_sha=sha(raw).hex(),state_sha=sh[i],
                     timing=timings[i],modes={})
            for mode in ("key","offset","storage"):
                if not i and mode!="key": continue
                enc_times=[]; dec_times=[]; packet=None
                # Alternate level 1 and 6; each codec has own size/cost evidence.
                for level in (1,6):
                    for _ in range(3):
                        stamp=time.process_time(); packet=encode(raw,base,mode=mode,level=level)
                        enc_times.append((time.process_time()-stamp)*1000)
                        stamp=time.process_time(); out=decode(packet,base)
                        dec_times.append((time.process_time()-stamp)*1000)
                        assert out==raw
                    assert data_sha256(torch.load(io.BytesIO(out),weights_only=True,map_location="cpu"))==sh[i]
                    row["modes"][mode+str(level)]=dict(bytes=len(packet),
                        encode_ms=statistics.median(enc_times[-3:]),
                        decode_ms=statistics.median(dec_times[-3:]))
            result.append(row)
        # Exact same-owner restore from archive bytes, not a projected digest.
        for i in reversed(range(len(bl))):
            base=bl[i-1] if i else None
            packet=encode(bl[i],base,mode="storage" if i else "key")
            restored=torch.load(io.BytesIO(decode(packet,base)),weights_only=True,map_location="cpu")
            core.load_runtime_state(restored,True)
            assert data_sha256(core.export_runtime_state())==sh[i]
            assert core.chemistry.tick==starts[i]
        return dict(seed=seed,zones=zones,width=width,physical_ticks=6,restored_all=7,rows=result)
    finally: core.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    res=dict(scope="CPU exact native reduced snapshots; no production codec",studies=[study(19,3,64),study(73,4,128)])
    Path(a.output).write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+"\n")
if __name__=="__main__":main()
