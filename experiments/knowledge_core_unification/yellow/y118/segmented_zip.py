"""Read a verified split native ZIP directly, without materializing a join."""
import bisect,hashlib,io,json,os
from pathlib import Path
class VerifiedParts(io.RawIOBase):
 def __init__(self,manifest):
  super().__init__();self.files=[];self.offsets=[0];self.pos=0
  p=Path(manifest);m=json.loads(p.read_text());self.manifest=m
  if m.get("format")!="y23-native-zip-parts-v1"or not 0<len(m["parts"])<=256:raise ValueError("bounded native part manifest")
  global_h=hashlib.sha256();names=set()
  try:
   for item in m["parts"]:
    name=item["file"];n=item["size"]
    if Path(name).name!=name or name in names or not 0<n<=64*1024**2:raise ValueError("safe bounded part")
    names.add(name);path=p.parent/name
    if path.is_symlink():raise ValueError("native part must be ordinary file")
    f=path.open("rb");self.files.append(f)
    if os.fstat(f.fileno()).st_size!=n:raise ValueError("part size mismatch")
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1<<20),b""):h.update(b);global_h.update(b)
    if h.hexdigest()!=item["sha256"]:raise ValueError("part hash mismatch")
    self.offsets.append(self.offsets[-1]+n)
   if self.offsets[-1]!=m["packed_size"]or global_h.hexdigest()!=m["packed_sha256"]:raise ValueError("packed identity mismatch")
  except BaseException:self.close();raise
 def readable(self):return True
 def seekable(self):return True
 def tell(self):
  if self.closed:raise ValueError("closed stream")
  return self.pos
 def seek(self,offset,whence=0):
  if self.closed:raise ValueError("closed stream")
  if whence==0:p=offset
  elif whence==1:p=self.pos+offset
  elif whence==2:p=self.offsets[-1]+offset
  else:raise ValueError("whence")
  if p<0:raise ValueError("negative seek")
  self.pos=p;return p
 def read(self,n=-1):
  if self.closed:raise ValueError("closed stream")
  left=self.offsets[-1]-self.pos
  if left<=0:return b""
  if n<0:n=left
  n=min(n,left)
  if n==0:return b""
  if n>64*1024**2:raise ValueError("read request exceeds bounded memory")
  result=[]
  while n:
   i=bisect.bisect_right(self.offsets,self.pos)-1;t=min(n,self.offsets[i+1]-self.pos)
   f=self.files[i];f.seek(self.pos-self.offsets[i]);b=f.read(t)
   if len(b)!=t:raise ValueError("short native part read")
   result.append(b);self.pos+=t;n-=t
  return b"".join(result)
 def readinto(self,b):
  x=self.read(len(b));b[:len(x)]=x;return len(x)
 def close(self):
  if not self.closed:
   for f in self.files:f.close()
  super().close()
