"""Compact canonical exact v2 transport of v1 detached banked snapshots."""
from pathlib import Path
import hashlib,struct,json,os,tempfile,zlib
from banked_archive import snapshot,load_raw,j,hex64,key,MAX_HEADER,MAX_PAYLOAD,MAX_ROWS,MAGIC as OLD
from osc_recognition import require
MAGIC=b'LANE-HDC-BANKS\x02';MAX_FRAME=2*1024*1024;MAX_META=4096

def varint(n):
 require(type(n)is int and 0<=n<2**63,'bounded unsigned varint');out=bytearray()
 while n>=128:out.append((n&127)|128);n>>=7
 out.append(n);return bytes(out)

class Cursor:
 def __init__(self,x):self.x=x;self.p=0
 def take(self,n):
  require(type(n)is int and 0<=n<=len(self.x)-self.p,'bounded frame extent');z=self.x[self.p:self.p+n];self.p+=n;return z
 def vint(self):
  start=self.p;v=0
  for i in range(9):
   x=self.take(1)[0];v|=(x&127)<<(7*i)
   if x<128:
    require(varint(v)==self.x[start:self.p],'canonical varint');return v
  raise ValueError('overlong varint')

def encode_rows(rows,has_digest):
 require(type(rows)is list and len(rows)<=MAX_ROWS,'bounded rows');out=bytearray(varint(len(rows)));prev=()
 for r in rows:
  require(type(r)is list and len(r)==(3 if has_digest else 2)and type(r[0])is list,'exact row schema');p=tuple(r[0]);require(key(p)and (not prev or p>prev),'ordered unique source path');common=0
  while common<min(len(prev),len(p))and prev[common]==p[common]:common+=1
  out+=varint(common)+varint(len(p)-common)
  for n in p[common:]:out+=varint(n)
  out+=varint(r[1])
  if has_digest:require(hex64(r[2]),'canonical full digest');out+=bytes.fromhex(r[2])
  prev=p
 return bytes(out)

def decode_rows(c,has_digest):
 n=c.vint();require(n<=MAX_ROWS,'bounded rows');rows=[];prev=()
 for i in range(n):
  p=c.vint();s=c.vint();require(p<=len(prev)and 0<=s<=16 and 1<=p+s<=16,'bounded path prefix/suffix');q=prev[:p]+tuple(c.vint()for _ in range(s));require(key(q)and (not prev or q>prev),'canonical source order');require(p==min(len(prev),len(q))or prev[p]!=q[p],'maximal shared prefix');v=c.vint();row=[list(q),v]
  if has_digest:row.append(c.take(32).hex())
  rows.append(row);prev=q
 return rows

def pack_v1(raw):
 require(type(raw)is bytes and raw.startswith(OLD)and len(raw)>len(OLD)+36 and hashlib.sha256(raw[:-32]).digest()==raw[-32:],'exact v1 frame');n=struct.unpack('>I',raw[len(OLD):len(OLD)+4])[0];require(0<n<=MAX_HEADER and len(raw)>=len(OLD)+4+n+32,'bounded old header');a=len(OLD)+4;h=json.loads(raw[a:a+n]);require(j(h)==raw[a:a+n],'canonical v1 header');directory=h.pop('directory');tomb=h.pop('tombstones');meta=j(h);payload=raw[a+n:-32];require(len(meta)<=MAX_META and len(payload)<=MAX_PAYLOAD,'bounded meta and payload');body=MAGIC+varint(len(meta))+meta+encode_rows(directory,True)+encode_rows(tomb,False)+payload;require(len(body)+32<=MAX_FRAME,'bounded v2 frame');return body+hashlib.sha256(body).digest()

def unpack_v2(raw,expected_pin,source):
 require(type(raw)is bytes and len(MAGIC)+32<len(raw)<=MAX_FRAME and hex64(expected_pin)and hex64(source),'bounded external frame/source pins');body,digest=raw[:-32],raw[-32:];require(body.startswith(MAGIC)and hashlib.sha256(body).digest()==digest and digest.hex()==expected_pin,'exact v2 frame pin');c=Cursor(body[len(MAGIC):]);n=c.vint();require(0<n<=MAX_META,'bounded metadata');meta=c.take(n);h=json.loads(meta);require(type(h)is dict and set(h)=={'version','source','seed','shapes','vocab','book_sha'}and j(h)==meta and h['source']==source,'exact source metadata');h['directory']=decode_rows(c,True);h['tombstones']=decode_rows(c,False);payload=c.take(len(c.x)-c.p);require(len(payload)<=MAX_PAYLOAD,'bounded trace');header=j(h);require(len(header)<=MAX_HEADER,'bounded reconstructed header');body1=OLD+struct.pack('>I',len(header))+header+payload;frame1=body1+hashlib.sha256(body1).digest();require(pack_v1(frame1)==raw,'exact canonical v2 re-encoding');return frame1

def load_compact(path,expected_pin,source):
 p=Path(path);require(p.is_file()and p.stat().st_size<=MAX_FRAME,'bounded file');
 with p.open('rb')as f:raw=f.read(MAX_FRAME+1)
 frame=unpack_v2(raw,expected_pin,source);return load_raw(frame,frame[-32:].hex(),source)

def save_compact(store,source,path):
 p=Path(path);require(not p.exists()and p.parent.is_dir(),'no-overwrite path');raw=pack_v1(snapshot(store,source)[0]);tmp=None
 try:
  fd,tmp=tempfile.mkstemp(prefix='.hdc-bank-v2-',dir=p.parent)
  with os.fdopen(fd,'wb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
  os.link(tmp,p);fd=os.open(p.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
  try:os.fsync(fd)
  finally:os.close(fd)
  return raw[-32:].hex()
 finally:
  if tmp is not None:os.unlink(tmp)
