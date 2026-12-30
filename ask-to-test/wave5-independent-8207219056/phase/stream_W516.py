"""Code-only reviewed design for exact raw native W export.
No owner construction/import, no active writer, no change to frozen V18 guard.
Future caller must separately authorize use, reserve raw bytes in evidence cap,
and independently authenticate actual current owner and W.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import gzip,hashlib,math,shutil,sys
import torch

def require(v,m):
 if not v:raise RuntimeError(m)
def file_sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def digest(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)
@dataclass(frozen=True)
class Float32Spec:
 rows:int
 cols:int
 tile_rows:int=16
 def __post_init__(self):
  require(type(self.rows)is int and type(self.cols)is int and type(self.tile_rows)is int and self.rows>0 and self.cols>0 and 1<=self.tile_rows<=self.rows,'exact positive predeclared shape/tile')
 @property
 def shape(self):return (self.rows,self.cols)
 @property
 def raw_bytes(self):return self.rows*self.cols*4
 @property
 def max_gzip_bytes(self):return self.raw_bytes+1024**2
NATIVE_516=Float32Spec(516,50257,16)
assert NATIVE_516.raw_bytes==103730448
EXPOSED_3679_RAW_W='13375508fd599b27acc27036c0bca0ef9253be6b52358ad921b48457865d0487'

def _export(path,tensor,spec,expected_raw_sha,guard,*,disk_floor=1536*1024**2,raw_reserved_bytes=None):
 """Streaming contiguous row tiles from actual caller-owned W, no full clone or base64."""
 p=Path(path);require(type(spec)is Float32Spec and sys.byteorder=='little','predeclared little-endian FP32 export')
 require(type(tensor)is torch.Tensor and tensor.dtype==torch.float32 and tensor.device.type=='cpu'and tuple(tensor.shape)==spec.shape,'exact native W declared shape/dtype/device')
 require(digest(expected_raw_sha)and type(raw_reserved_bytes)is int and raw_reserved_bytes==spec.raw_bytes,'exact evidence byte reservation and expected actual W SHA')
 require(type(disk_floor)is int and disk_floor>=0 and shutil.disk_usage(p.parent).free>=disk_floor+spec.max_gzip_bytes,'disk budget before exact W export')
 guard();h=hashlib.sha256();n=0;rows=[]
 with p.open('xb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=1)as z:
   for row in range(0,spec.rows,spec.tile_rows):
    guard();end=min(row+spec.tile_rows,spec.rows)
    tile=tensor[row:end].detach().contiguous()
    require(bool(torch.isfinite(tile).all()),'actual finite raw W tile')
    b=tile.numpy().tobytes();expected=(end-row)*spec.cols*4
    require(len(b)==expected and n+len(b)<=spec.raw_bytes,'exact represented tile byte count')
    h.update(b);z.write(b)
    rows.append(dict(start_row=row,end_row=end,offset=n,raw_bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
    n+=len(b)
    require(f.tell()<=spec.max_gzip_bytes and shutil.disk_usage(p.parent).free>=disk_floor,'bounded stream bytes and disk floor')
    del tile,b
  f.flush()
 require(n==spec.raw_bytes and h.hexdigest()==expected_raw_sha and p.stat().st_size<=spec.max_gzip_bytes,'exact final native W bytes/sha and compressed cap')
 guard()
 return dict(file=p.name,encoding='gzip-FP32-little-endian-row-major',shape=list(spec.shape),dtype='float32',raw_bytes=n,raw_sha256=h.hexdigest(),gzip_bytes=p.stat().st_size,gzip_sha256=file_sha(p),tile_rows=spec.tile_rows,tiles=rows,evidence_raw_reserved_bytes=raw_reserved_bytes)

def export_native_W516(path,tensor,expected_raw_sha,guard,*,raw_reserved_bytes):
 return _export(path,tensor,NATIVE_516,expected_raw_sha,guard,raw_reserved_bytes=raw_reserved_bytes)

def _load(path,ix,spec,expected_raw_sha,guard):
 """Independent exact byte replay: preallocate W and fill row tiles with readinto."""
 p=Path(path)
 require(type(spec)is Float32Spec and sys.byteorder=='little' and digest(expected_raw_sha),'exact independent declared export spec')
 require(ix['encoding']=='gzip-FP32-little-endian-row-major' and ix['shape']==list(spec.shape)and ix['dtype']=='float32'and ix['raw_bytes']==ix['evidence_raw_reserved_bytes']==spec.raw_bytes and ix['tile_rows']==spec.tile_rows and ix['raw_sha256']==expected_raw_sha,'exact independent shape/byte/sha metadata')
 require(p.name==ix['file']and p.stat().st_size==ix['gzip_bytes']<=spec.max_gzip_bytes and file_sha(p)==ix['gzip_sha256'],'exact compressed artifact SHA/byte cap')
 tile_count=math.ceil(spec.rows/spec.tile_rows);require(len(ix['tiles'])==tile_count,'exact number of row tiles')
 guard();W=torch.empty(spec.shape,dtype=torch.float32);arr=W.numpy();h=hashlib.sha256();n=0
 with gzip.open(p,'rb')as z:
  for i,row in enumerate(range(0,spec.rows,spec.tile_rows)):
   guard();end=min(spec.rows,row+spec.tile_rows);m=memoryview(arr[row:end]).cast('B');size=(end-row)*spec.cols*4
   rec=ix['tiles'][i];require(rec['start_row']==row and rec['end_row']==end and rec['offset']==n and rec['raw_bytes']==size and digest(rec['sha256']) and len(m)==size,'exact ordered tile metadata')
   done=0
   while done<size:
    k=z.readinto(m[done:]);require(type(k)is int and k>0 and k<=size-done,'complete exact decompressed tile')
    done+=k
   require(hashlib.sha256(m).hexdigest()==rec['sha256'] and bool(torch.isfinite(W[row:end]).all()),'exact tile SHA/raw finite')
   h.update(m);n+=size;del m
  require(z.read(1)==b'','no trailing decompressed bytes')
 require(n==spec.raw_bytes and h.hexdigest()==expected_raw_sha,'exact independently reconstructed W byte SHA')
 guard();return W

def load_native_W516(path,ix,expected_raw_sha,guard):
 return _load(path,ix,NATIVE_516,expected_raw_sha,guard)
