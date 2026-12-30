"""Bounded detached exact banked pointer snapshot, no current source authority."""
from pathlib import Path
import hashlib,json,struct,os,tempfile
import numpy as np
from banked_bipolar import BankedBipolar,Entry
from osc_recognition import require
MAGIC=b'LANE-HDC-BANKS\x01';MAX_HEADER=8*1024*1024;MAX_PAYLOAD=64*1024;MAX_ROWS=9600

def j(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
def hex64(x):return type(x)is str and len(x)==64 and all(y in '0123456789abcdef'for y in x)
def key(x):return type(x)is tuple and 1<=len(x)<=16 and all(type(t)is int and 0<=t<2**31 for t in x)
def book_sha(s):
 h=hashlib.sha256(b'lane.hdc.packed-bank-book.v1\0')
 for b in s.banks:
  for a in b.books:
   require(type(a)is np.ndarray and a.dtype==np.uint8 and a.flags.c_contiguous,'canonical book');h.update(np.asarray(a.shape,dtype='<i8').tobytes());h.update(a.tobytes())
 return h.hexdigest()
def snapshot(s,source):
 require(type(s)is BankedBipolar and hex64(source)and len(s.directory)<=MAX_ROWS and len(s.tombstones)<=MAX_ROWS,'bounded detached source snapshot');rows=[];tomb=[]
 for k,e in sorted(s.directory.items()):
  require(key(k)and type(e)is Entry and type(e.revision)is int and 0<=e.revision<2**63 and hex64(e.digest)and e.revision>s.tombstones.get(k,-1),'current source directory');rows.append([list(k),e.revision,e.digest])
 for k,v in sorted(s.tombstones.items()):require(key(k)and type(v)is int and 0<=v<2**63,'strict tombstone');tomb.append([list(k),v])
 for b,sh in zip(s.banks,s.shapes):require(b.shape==sh and b.trace.shape==sh and b.trace.dtype==np.int16 and not b.directory and not b.tombstones,'shared directory only')
 h=dict(version=1,source=source,seed=s.seed,shapes=[list(x)for x in s.shapes],vocab=s.vocab,book_sha=book_sha(s),directory=rows,tombstones=tomb);header=j(h);payload=b''.join(b.trace.astype('<i2',copy=False).tobytes(order='C')for b in s.banks);require(len(header)<=MAX_HEADER and len(payload)<=MAX_PAYLOAD,'archive bounds');frame=MAGIC+struct.pack('>I',len(header))+header+payload;digest=hashlib.sha256(frame).digest();return frame+digest,digest.hex(),len(header),len(payload)
def save(s,source,path):
 p=Path(path);require(not p.exists()and p.parent.is_dir(),'no-overwrite path');raw,pin,h,pay=snapshot(s,source);tmp=None
 try:
  fd,tmp=tempfile.mkstemp(prefix='.hdc-bank-',dir=p.parent)
  with os.fdopen(fd,'wb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
  os.link(tmp,p);fd=os.open(p.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
  try:os.fsync(fd)
  finally:os.close(fd)
  return dict(pin=pin,file_bytes=len(raw),header_bytes=h,trace_bytes=pay,omitted_book_bytes=s.book_bytes)
 finally:
  if tmp is not None:os.unlink(tmp)
def load(path,expected_pin,source):
 require(hex64(expected_pin)and hex64(source),'expected external commitments');p=Path(path);limit=len(MAGIC)+4+MAX_HEADER+MAX_PAYLOAD+32;require(p.is_file()and p.stat().st_size<=limit,'bounded file');
 with p.open('rb')as f:raw=f.read(limit+1)
 return load_raw(raw,expected_pin,source)
def load_raw(raw,expected_pin,source):
 require(hex64(expected_pin)and hex64(source),'expected external commitments');limit=len(MAGIC)+4+MAX_HEADER+MAX_PAYLOAD+32
 require(type(raw)is bytes and len(MAGIC)+4+32<len(raw)<=limit,'bounded actual read');body,digest=raw[:-32],raw[-32:];require(hashlib.sha256(body).digest()==digest and digest.hex()==expected_pin and body.startswith(MAGIC),'exact frame pin');n=struct.unpack('>I',body[len(MAGIC):len(MAGIC)+4])[0];require(0<n<=MAX_HEADER and len(body)>=len(MAGIC)+4+n,'bounded header');rawh=body[len(MAGIC)+4:len(MAGIC)+4+n];h=json.loads(rawh);require(type(h)is dict and set(h)=={'version','source','seed','shapes','vocab','book_sha','directory','tombstones'}and j(h)==rawh and type(h['version'])is int and h['version']==1 and h['source']==source and hex64(h['book_sha']),'canonical exact source header');require(type(h['seed'])is int and -(2**31)<=h['seed']<2**31 and type(h['vocab'])is int and 0<h['vocab']<=65536,'bounded code generation');require(type(h['shapes'])is list and 1<=len(h['shapes'])<=8 and all(type(x)is list and 1<=len(x)<=3 and all(type(d)is int and 0<d<=4096 and d%8==0 for d in x)for x in h['shapes']),'bounded shapes');shapes=tuple(tuple(x)for x in h['shapes']);require(sum(int(np.prod(sh))for sh in shapes)==4096,'exact trace geometry');require(type(h['directory'])is list and len(h['directory'])<=MAX_ROWS and type(h['tombstones'])is list and len(h['tombstones'])<=MAX_ROWS,'bounded source directory');payload=body[len(MAGIC)+4+n:];require(len(payload)==8192,'exact counter extent')
 s=BankedBipolar(h['seed'],shapes,h['vocab']);require(book_sha(s)==h['book_sha'],'regenerated codebook mismatch');p0=0
 for b in s.banks:
  k=b.D*2;b.trace=np.frombuffer(payload[p0:p0+k],dtype='<i2').copy().reshape(b.shape);p0+=k
 for row in h['tombstones']:
  require(type(row)is list and len(row)==2 and type(row[0])is list,'exact tombstone row');k=tuple(row[0]);v=row[1];require(key(k)and type(v)is int and 0<=v<2**63 and k not in s.tombstones,'unique monotone tombstone');s.tombstones[k]=v
 for row in h['directory']:
  require(type(row)is list and len(row)==3 and type(row[0])is list,'exact source row');k=tuple(row[0]);v,d=row[1:];require(key(k)and type(v)is int and 0<=v<2**63 and hex64(d)and k not in s.directory and v>s.tombstones.get(k,-1),'unique current source revision');s.directory[k]=Entry(v,d)
 # Re-encode receiver for exact canonical parity; this is still a detached archive.
 require(snapshot(s,source)[1]==expected_pin,'receiver snapshot frame mismatch');return s
