"""Lossless portable typed FP32 deduplication and transport shards.

Input is a native evidence JSON.xz with typed-array receipts
{shape,data:base64,sha256}. Deduplicate exact raw bytes by SHA, preserve
every logical field and shape. No pickle or numerical quantization.
Each compressed stream shard <=512 KiB, reconstruct + verify every array,
canonical logical SHA and all compressed byte SHAs before writing output.
"""
from __future__ import annotations
import argparse,base64,json,lzma,hashlib,math
from pathlib import Path

FORMAT="BLUE-native-typed-dedup-shards-v1"
PACK_FORMAT="BLUE-native-typed-dedup-v1"
CAP=512*1024

def sha(b):return hashlib.sha256(b).hexdigest()
def canonical_sha(v):return sha(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
def validate(raw,shape,digest):
    if (not isinstance(shape,list) or not all(type(v)is int and v>=0 for v in shape)
        or len(raw)!=4*math.prod(shape) or sha(raw)!=digest):
        raise ValueError("invalid exact little-endian FP32 payload")

def compact(data,shuffle=False):
    table={};refs=0
    def visit(v):
        nonlocal refs
        if isinstance(v,dict):
            if set(v)=={"shape","data","sha256"}:
                raw=base64.b64decode(v["data"],validate=True)
                validate(raw,v["shape"],v["sha256"])
                key=v["sha256"]
                # Optional lossless byte-plane shuffle improves compression
                # for high-order float bytes without quantizing mantissas.
                if shuffle:
                    if base64.b64encode(raw).decode()!=v["data"]:raise ValueError("noncanonical base64")
                    encoded={"encoding":"f32-byte-shuffle","data":base64.b64encode(b"".join(raw[j::4] for j in range(4))).decode()}
                else:encoded=v["data"]
                if key in table and table[key]!=encoded:raise ValueError("SHA collision or noncanonical base64")
                table[key]=encoded;refs+=1
                return {"__f32_ref__":key,"shape":v["shape"]}
            return {k:visit(a) for k,a in v.items()}
        if isinstance(v,list):return [visit(a) for a in v]
        return v
    body=visit(data)
    return dict(format=PACK_FORMAT,typed_payloads=table,typed_references=refs,body=body)

def expand(packed):
    if not isinstance(packed,dict) or packed.get("format")!=PACK_FORMAT:raise ValueError("unsupported packed format")
    table=packed["typed_payloads"];seen=set();refs=0;decoded={}
    def visit(v):
        nonlocal refs
        if isinstance(v,dict):
            if set(v)=={"__f32_ref__","shape"}:
                k=v["__f32_ref__"];encoded=table[k]
                if k not in decoded:
                    if isinstance(encoded,str):decoded[k]=base64.b64decode(encoded,validate=True)
                    elif isinstance(encoded,dict) and encoded.get("encoding")=="f32-byte-shuffle":
                        plane=base64.b64decode(encoded["data"],validate=True)
                        if len(plane)%4:raise ValueError("bad shuffled FP32 size")
                        n=len(plane)//4;raw=bytearray(len(plane))
                        for j in range(4):raw[j::4]=plane[j*n:(j+1)*n]
                        decoded[k]=bytes(raw)
                    else:raise ValueError("unknown typed payload encoding")
                validate(decoded[k],v["shape"],k);seen.add(k);refs+=1
                return {"shape":v["shape"],"data":encoded if isinstance(encoded,str) else base64.b64encode(decoded[k]).decode(),"sha256":k}
            return {k:visit(a) for k,a in v.items()}
        if isinstance(v,list):return [visit(a) for a in v]
        return v
    out=visit(packed["body"])
    if refs!=packed["typed_references"] or seen!=set(table):raise ValueError("unused/missing typed receipt references")
    return out

def pack_shards(source,manifest_path,max_bytes=CAP,shuffle=False):
    if not 0<max_bytes<600*1024:raise ValueError("shard must be <600 KiB")
    source=Path(source);manifest_path=Path(manifest_path)
    raw=source.read_bytes();data=json.loads(lzma.decompress(raw))
    packed=compact(data,shuffle=shuffle)
    if expand(packed)!=data:raise ValueError("exact logical expansion mismatch")
    logical=canonical_sha(data)
    payload=lzma.compress(json.dumps(packed,separators=(",",":"),allow_nan=False).encode(),preset=6)
    parts=[];prefix=manifest_path.stem.removesuffix("_manifest")
    for start in range(0,len(payload),max_bytes):
        piece=payload[start:start+max_bytes];name=f"{prefix}.part{len(parts):03d}.xz"
        (manifest_path.parent/name).write_bytes(piece)
        parts.append(dict(path=name,nbytes=len(piece),sha256=sha(piece)))
    manifest=dict(format=FORMAT,source_filename=source.name,source_xz_nbytes=len(raw),source_xz_sha256=sha(raw),
                  logical_data_canonical_sha256=logical,packed_nbytes=len(payload),packed_sha256=sha(payload),
                  typed_references=packed["typed_references"],unique_typed_payloads=len(packed["typed_payloads"]),byte_shuffle=bool(shuffle),
                  parts=parts,byte_reconstruction_verified=True,typed_data_reconstruction_verified=True)
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
    check=rebuild(manifest_path)
    if check!=data:raise ValueError("verified reassembly not equal to source")
    return manifest

def rebuild(manifest_path,target=None):
    p=Path(manifest_path);m=json.loads(p.read_text())
    if m.get("format")!=FORMAT:raise ValueError("unsupported shard manifest")
    parts=[]
    for row in m["parts"]:
        name=row["path"]
        if Path(name).name!=name:raise ValueError("unsafe nonlocal shard filename")
        b=(p.parent/name).read_bytes()
        if len(b)>=600*1024 or len(b)!=row["nbytes"] or sha(b)!=row["sha256"]:raise ValueError("invalid shard SHA or size")
        parts.append(b)
    payload=b"".join(parts)
    if len(payload)!=m["packed_nbytes"] or sha(payload)!=m["packed_sha256"]:raise ValueError("packed compressed SHA mismatch")
    packed=json.loads(lzma.decompress(payload))
    if packed["typed_references"]!=m["typed_references"] or len(packed["typed_payloads"])!=m["unique_typed_payloads"]:raise ValueError("packed typed count mismatch")
    data=expand(packed)
    if canonical_sha(data)!=m["logical_data_canonical_sha256"]:raise ValueError("canonical logical exact SHA mismatch")
    if target is not None:
        target=Path(target);raw=json.dumps(data,allow_nan=False,separators=(",",":")).encode()
        target.write_bytes(lzma.compress(raw,preset=3) if target.suffix==".xz" else raw)
    return data

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--rebuild",type=Path);p.add_argument("--shuffle",action="store_true")
    a=p.parse_args()
    if a.source is not None:
        m=pack_shards(a.source,a.manifest,shuffle=a.shuffle);print(a.manifest.name,m["source_xz_nbytes"],m["packed_nbytes"],len(m["parts"]),m["typed_references"],m["unique_typed_payloads"],flush=True)
    elif a.rebuild is not None:rebuild(a.manifest,a.rebuild);print("verified typed reassembly",a.rebuild,flush=True)
    else:p.error("provide --source or --rebuild")
if __name__=="__main__":main()
