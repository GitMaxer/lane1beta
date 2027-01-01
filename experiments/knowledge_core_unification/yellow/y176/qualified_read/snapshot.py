"""Non-executable bounded portable record snapshots; no native authority."""
from dataclasses import dataclass
import hashlib,struct,sys,math,itertools
from .codec import Binding,PackedDelta,MODES,valid_sha,D
from .bank import Bank,Record,export_records,req,seal
MAGIC=b"ZQREAD1\x00"
MAGIC2=b"ZQREAD2\x00"
HEADER=struct.Struct("<8sIB3x32sQ")
RECORD=struct.Struct("<IHBBddH")
MODES_BY_ID=("zero","signed_zero","int4","int8","fp16","fp32")
LIMIT=96<<20
MAX_RECORDS=32768
MAX_PAYLOAD=64<<20
ZERO32=bytes(32)
def digest(b):return hashlib.sha256(b).hexdigest()
def epoch_valid(v):
 return type(v)is tuple and 0<len(v)<=32 and all(type(e)is int and 0<=e<2**64 for e in v)
def freeze(bank,owner,revision,epochs,*,version=1):
 req(sys.byteorder=="little"and valid_sha(revision)and epoch_valid(epochs)and type(version)is int and version in (1,2),"little-endian bounded revision/version")
 R=export_records(bank,owner,revision,epochs);body=bytearray();sources=set()
 req(len(R)<=MAX_RECORDS,"snapshot record capacity")
 for r in R:
  r.decode();b=r.binding;s=b.source.encode("utf-8",errors="strict")
  req(0<len(s)<=1024 and b.source not in sources,"unique bounded source identity");sources.add(b.source)
  if r.packed is None:
   mode="zero"if r.zero_mask is None else"signed_zero";payload=r.zero_mask or b"";scale=error=0.;packed_digest=ZERO32
  else:
   mode=r.packed.mode;payload=r.packed.payload;scale=r.packed.scale or 0.;error=r.packed.error_bound;packed_digest=bytes.fromhex(r.packed.digest)
  body+=RECORD.pack(b.row,len(s),MODES_BY_ID.index(mode),int(r.exact),scale,error,len(payload))
  body+=s+bytes.fromhex(b.source_digest)+bytes.fromhex(b.fact_digest)+bytes.fromhex(r.original_sha)
  if version==1:body+=bytes.fromhex(r.seal)+packed_digest
  body+=payload
  req(len(body)<=LIMIT,"snapshot byte capacity")
 head=HEADER.pack(MAGIC if version==1 else MAGIC2,len(R),len(epochs),bytes.fromhex(revision),len(body));ep=b"".join(struct.pack("<Q",e)for e in epochs)
 data=head+ep+body
 req(len(data)+32<=LIMIT,"snapshot byte capacity")
 data+=hashlib.sha256(data).digest()
 return data,digest(data)
def scan_snapshot(data,expected_snapshot_sha,owner,revision,epochs,expected_bindings):
 req(sys.byteorder=="little"and type(data)is bytes and HEADER.size+40<=len(data)<=LIMIT and valid_sha(expected_snapshot_sha)and digest(data)==expected_snapshot_sha,"trusted snapshot byte digest mismatch")
 req(valid_sha(revision)and epoch_valid(epochs)and owner is not None,"bounded live scope")
 magic,count,ne,rev,size=HEADER.unpack_from(data);req(magic in (MAGIC,MAGIC2) and 0<=count<=MAX_RECORDS and 0<ne<=32 and data[13:16]==b"\x00"*3 and ne==len(epochs)and rev.hex()==revision,"snapshot header or revision")
 version=1 if magic==MAGIC else 2;nsha=5 if version==1 else 3
 off=HEADER.size;end=off+ne*8;req(end+size+32==len(data),"snapshot length mismatch")
 actual=tuple(v[0]for v in struct.iter_unpack("<Q",data[off:end]));req(actual==epochs and hashlib.sha256(memoryview(data)[:-32]).digest()==data[-32:],"snapshot epoch or body integrity")
 expected=tuple(itertools.islice(expected_bindings,count+1));req(len(expected)==count and all(type(b)is Binding for b in expected)and len({b.row for b in expected})==len({b.source for b in expected})==count,"actual expected distinct source inventory")
 for b in expected:b.validate()
 E={b.row:b for b in expected};start=end;end+=size
 def records():
  off=start;previous=-1;total=0
  for _ in range(count):
   req(off+RECORD.size<=end,"truncated record header")
   record_offset=off;row,ns,mid,exact,scale,error,npay=RECORD.unpack_from(data,off);off+=RECORD.size
   req(row>previous and row in E and 0<ns<=1024 and 0<=mid<len(MODES_BY_ID)and exact in (0,1) and math.isfinite(scale)and math.isfinite(error)and error>=0 and math.copysign(1.,scale)>0 and math.copysign(1.,error)>0,"noncanonical record header")
   mode=MODES_BY_ID[mid];want=0 if mode=="zero"else(D+7)//8 if mode=="signed_zero"else MODES[mode]
   req(npay==want and off+ns+32*nsha+npay<=end,"invalid bounded record length")
   source=data[off:off+ns].decode("utf-8",errors="strict");off+=ns
   q=[data[off+i*32:off+(i+1)*32]for i in range(nsha)];off+=32*nsha
   payload=data[off:off+npay];off+=npay;previous=row
   binding=Binding(row,source,q[0].hex(),q[1].hex());binding.validate();req(binding==E[row],"current expected source binding mismatch")
   if mid<2:
    req(scale==0. and error==0. and (version==2 or q[4]==ZERO32) and exact==1,"invalid zero metadata")
    packed=None;mask=payload if mid==1 else None
    req(mid!=1 or any(payload),"noncanonical all-positive zero mask")
   else:
    req((version==2 or q[4]!=ZERO32) and ((mode in ("int4","int8")and scale>0)or(mode in ("fp16","fp32")and scale==0.)),"invalid packed metadata")
    packed=PackedDelta(binding,mode,payload,scale if mode in("int4","int8")else None,error,"")
    h=q[4].hex()if version==1 else digest(packed.header()+b"\x00"+payload)
    packed=PackedDelta(binding,mode,payload,packed.scale,error,h);mask=None
   original=q[2].hex()
   identity=packed.digest if packed is not None else "zero"if mask is None else"signed-zero:"+digest(mask)
   record_seal=q[3].hex()if version==1 else seal(binding,identity,original,bool(exact))
   r=Record(binding,packed,mask,original,bool(exact),record_seal);r.decode()
   total+=len(mask)if packed is None and mask is not None else 0 if packed is None else packed.body_bytes()
   req(total<=MAX_PAYLOAD,"snapshot decoded payload capacity")
   yield record_offset,r,total
  req(off==end,"unexpected trailing snapshot record data")
 return count,records()

def restore(data,expected_snapshot_sha,owner,revision,epochs,expected_bindings):
 count,records=scan_snapshot(data,expected_snapshot_sha,owner,revision,epochs,expected_bindings)
 return Bank(owner,revision,epochs,(r for _,r,_ in records))
