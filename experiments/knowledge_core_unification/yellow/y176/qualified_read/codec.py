"""Experimental immutable compressed source-delta storage.
This is ONLY storage validation; callers must enforce native current fact,
source occurrence, unique row and query permission separately.
"""
from dataclasses import dataclass
import hashlib,json,math
import numpy as np
NORM_SAFETY=1.+2048*np.finfo(np.float64).eps
def upper_norm(x,axis=None):return np.nextafter(np.linalg.norm(x,axis=axis)*NORM_SAFETY,np.inf)
D=516
MODES={"fp32":2064,"fp16":1032,"int8":516,"int4":258}
def require(x,m):
 if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def valid_sha(v):return isinstance(v,str)and len(v)==64 and all(c in "0123456789abcdef"for c in v)
@dataclass(frozen=True)
class Binding:
 row:int
 source:str
 source_digest:str
 fact_digest:str
 def validate(self):
  require(type(self.row)is int and 0<=self.row<2**31 and type(self.source)is str and 0<len(self.source)<=256 and valid_sha(self.source_digest) and valid_sha(self.fact_digest),"invalid storage binding")
@dataclass(frozen=True)
class PackedDelta:
 binding:Binding
 mode:str
 payload:bytes
 scale:float|None
 error_bound:float
 digest:str
 def header(self):
  return json.dumps([self.binding.row,self.binding.source,self.binding.source_digest,self.binding.fact_digest,self.mode,self.scale,self.error_bound],allow_nan=False,separators=(",",":")).encode()
 def body_bytes(self):return len(self.payload)+(4 if self.scale is not None else 0)+8
 def decode(self):
  self.binding.validate()
  require(self.mode in MODES and type(self.payload)is bytes and len(self.payload)==MODES[self.mode]and math.isfinite(self.error_bound)and self.error_bound>=0,"invalid packed correction")
  require(self.digest==sha(self.header()+b"\x00"+self.payload),"correction integrity mismatch")
  if self.mode in ("fp32","fp16"):
   require(self.scale is None,"float correction cannot have scale")
   v=np.frombuffer(self.payload,dtype=np.float32 if self.mode=="fp32"else np.float16).astype(np.float32)
  else:
   require(type(self.scale)is float and math.isfinite(self.scale)and self.scale>0 and float(np.float32(self.scale))==self.scale,"exact positive FP32 scale required")
   if self.mode=="int8":
    codes=np.frombuffer(self.payload,np.int8);require(np.all(codes>=-127),"reserved int8 code")
   else:
    x=np.frombuffer(self.payload,np.uint8);c=np.empty(D,np.uint8);c[0::2]=x&15;c[1::2]=x>>4
    require(np.all(c<=14),"reserved int4 code");codes=c.astype(np.int8)-7
   v=(codes.astype(np.float32)*np.float32(self.scale)).astype(np.float32)
  require(v.shape==(D,)and v.dtype==np.float32 and np.isfinite(v).all(),"invalid decoded correction")
  v.setflags(write=False);return v
def pack(binding,x,mode):
 binding.validate();v=np.asarray(x,dtype=np.float32)
 require(v.shape==(D,)and np.isfinite(v).all()and mode in MODES,"invalid correction coordinates")
 scale=None
 if mode=="fp32":payload=v.tobytes();out=np.frombuffer(payload,np.float32)
 elif mode=="fp16":payload=v.astype(np.float16).tobytes();out=np.frombuffer(payload,np.float16).astype(np.float32)
 else:
  limit=7 if mode=="int4"else 127;scale=float(np.float32(np.max(np.abs(v))/float(limit)))if np.any(v)else 1.
  require(scale>0 and math.isfinite(scale),"invalid quantization scale")
  codes=np.clip(np.rint(v.astype(np.float64)/scale),-limit,limit).astype(np.int8)
  if mode=="int8":payload=codes.tobytes()
  else:
   u=(codes+7).astype(np.uint8);payload=(u[0::2]|(u[1::2]<<4)).tobytes()
  out=(codes.astype(np.float32)*np.float32(scale)).astype(np.float32)
 require(np.isfinite(out).all(),"nonfinite encoded correction")
 error=float(upper_norm(out.astype(np.float64)-v.astype(np.float64)))
 e=PackedDelta(binding,mode,payload,scale,error,"")
 result=PackedDelta(binding,mode,payload,scale,error,sha(e.header()+b"\x00"+payload))
 require(np.array_equal(result.decode(),out),"packed roundtrip differs")
 return result
