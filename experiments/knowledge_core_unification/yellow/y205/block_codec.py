"""Experimental byte-preserving optional block-elision of existing PackedDelta."""
from dataclasses import dataclass
import numpy as np
from qualified_read.codec import PackedDelta,MODES,require
BOUNDS=(0,128,384,512,516)
def spans(mode):
 require(mode in MODES,"known original packed mode")
 if mode=="int4":return tuple((a//2,b//2)for a,b in zip(BOUNDS,BOUNDS[1:]))
 scale={"int8":1,"fp16":2,"fp32":4}[mode]
 return tuple((a*scale,b*scale)for a,b in zip(BOUNDS,BOUNDS[1:]))
def zero_bytes(mode,n):return (b"\x77" if mode=="int4" else b"\x00")*n
def dtype(mode):return np.dtype(np.float16 if mode=="fp16" else np.float32)
@dataclass(frozen=True,slots=True)
class Elided:
 binding:object
 mode:str
 scale:float|None
 error_bound:float
 digest:str
 mask:int
 payload:bytes
 def body_bytes(self):return 1+len(self.payload)+(4 if self.scale is not None else 0)+8
 def _expand_raw(self):
  require(self.mode in MODES,"known elided packed mode")
  require(type(self.mask)is int and 0<=self.mask<=255 and type(self.payload)is bytes and 0<len(self.payload)<MODES[self.mode],"bounded block encoding")
  p=0;out=[]
  for i,(l,h)in enumerate(spans(self.mode)):
   tag=(self.mask>>(2*i))&3;n=h-l;count=BOUNDS[i+1]-BOUNDS[i]
   if tag==0:
    require(p+n<=len(self.payload),"truncated raw block");chunk=self.payload[p:p+n];p+=n
   elif tag==1:chunk=zero_bytes(self.mode,n)
   elif tag==2:
    require(self.mode in ("fp16","fp32"),"signed zero only float")
    bits=(count+7)//8;require(p+bits<=len(self.payload),"truncated signed zero mask")
    z=self.payload[p:p+bits];p+=bits
    require(count%8==0 or (z[-1]&((1<<(8-count%8))-1))==0,"noncanonical mask padding")
    sg=np.unpackbits(np.frombuffer(z,np.uint8))[:count]
    dt=dtype(self.mode);uint=np.uint16 if dt.itemsize==2 else np.uint32
    chunk=(sg.astype(uint)<<(8*dt.itemsize-1)).tobytes()
   else:raise ValueError("reserved block tag")
   out.append(chunk)
  require(p==len(self.payload),"trailing packed block bytes")
  raw=b"".join(out);return PackedDelta(self.binding,self.mode,raw,self.scale,self.error_bound,self.digest)
 def expand(self):
  r=self._expand_raw();r.decode();return r
 def decode(self):return self._expand_raw().decode()
def encode(p):
 require(type(p)is PackedDelta,"exact original packed delta only");p.decode();mask=0;out=[]
 for i,(l,h)in enumerate(spans(p.mode)):
  raw=p.payload[l:h]
  if raw==zero_bytes(p.mode,h-l):tag=1;part=b""
  elif p.mode in ("fp16","fp32") and not np.count_nonzero(np.frombuffer(raw,dtype(p.mode))):
   tag=2;part=np.packbits(np.signbit(np.frombuffer(raw,dtype(p.mode)))).tobytes()
  else:tag=0;part=raw
  mask|=tag<<(2*i);out.append(part)
 payload=b"".join(out)
 if not payload or 1+len(payload)>=len(p.payload):return p
 q=Elided(p.binding,p.mode,p.scale,p.error_bound,p.digest,mask,payload)
 require(q.expand()==p,"exact original payload reconstruction")
 return q
