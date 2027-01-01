"""Lossless batched scalar framing for exact existing runtime data SHA.
No omitted paths or version cache, all native tensor bits still hashed.
Only optimizes full data_sha256 equivalent; official digest is independent
oracle, no weaker guard or different identity.
"""
import hashlib,struct
import torch
from ziwago.organism.trainer_handoff import _tensor_chunks,HandoffError
HEADER=b'ziwago.trainer-handoff.data.v1\0'
def frame(tag,raw=b''):return tag+struct.pack('>Q',len(raw))+raw
def simple(v):
 return v is None or type(v) in (bool,int,float) or isinstance(v,(str,bytes))
def scalar(v):
 if v is None:return b'n'+b'\0'*8
 if type(v) is bool:return b'b'+b'\0'*7+b'\1'+(b'1' if v else b'0')
 if type(v) is int:return frame(b'i',str(v).encode('ascii'))
 if type(v) is float:return b'f'+b'\0'*7+b'\10'+struct.pack('>d',v)
 if isinstance(v,str):return frame(b's',v.encode('utf-8'))
 if isinstance(v,bytes):return frame(b'y',bytes(v))
 raise HandoffError('unsupported runtime scalar')
def key_bytes(v):
 if simple(v):return scalar(v)
 if isinstance(v,tuple):return frame(b'q',struct.pack('>Q',len(v)))+b''.join(key_bytes(x) for x in v)
 raise HandoffError('unsupported runtime map key')
def fast_sha256(value):
 h=hashlib.sha256(HEADER);tensors={};keys={}
 def visit(x):
  if simple(x):h.update(scalar(x));return
  if isinstance(x,torch.Tensor):
   if x.layout!=torch.strided or x.is_quantized:raise HandoffError('only dense native tensors')
   inner=tensors.get(id(x))
   if inner is None:
    hh=hashlib.sha256()
    for c in _tensor_chunks(x):hh.update(memoryview(c))
    inner=hh.digest();tensors[id(x)]=inner
   h.update(frame(b't',str((str(x.dtype),tuple(x.shape))).encode('ascii')+b'\0'+inner));return
  if isinstance(x,(tuple,list)):
   h.update(frame(b'q' if isinstance(x,tuple) else b'l',struct.pack('>Q',len(x))))
   if all(simple(v) for v in x):h.update(b''.join(map(scalar,x)))
   else:
    # Batch consecutive scalar runs; nested container order unchanged.
    buf=[]
    for v in x:
     if simple(v):buf.append(scalar(v))
     else:
      if buf:h.update(b''.join(buf));buf.clear()
      visit(v)
    if buf:h.update(b''.join(buf))
   return
  if isinstance(x,dict):
   h.update(frame(b'd',struct.pack('>Q',len(x))));order=[]
   for k,v in x.items():
    c=keys.get(k) if type(k) is str else None
    if c is None:
     b=key_bytes(k);c=(hashlib.sha256(b).digest(),b)
     if type(k) is str and len(keys)<4096:keys[k]=c
    order.append((c[0],c[1],v))
   order.sort(key=lambda t:t[0]);buf=[]
   for _,b,v in order:
    if simple(v):buf.extend((b,scalar(v)))
    else:
     if buf:h.update(b''.join(buf));buf.clear()
     h.update(b);visit(v)
   if buf:h.update(b''.join(buf))
   return
  raise HandoffError(f'Unsupported runtime data type: {type(x).__name__}')
 visit(value);return h.hexdigest()
