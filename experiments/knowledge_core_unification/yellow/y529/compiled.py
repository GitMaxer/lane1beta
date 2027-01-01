"""One-pass exact immutable runtime reference + existing framed SHA.
No version/pointer equality is trusted. Byte copies are immutable even if a
borrowed snapshot aliases live tensors. Compile synchronously on isolated
current owner; verification scans all current logical bytes."""
from dataclasses import dataclass
import hashlib,struct
import numpy as np
import torch
from ziwago.organism.trainer_handoff import _tensor_chunks,HandoffError
from experiments.knowledge_core_unification.yellow.y528.exact_tree import keyid
HEADER=b'ziwago.trainer-handoff.data.v1\0'
def put(h,tag,raw=b''):
 h.update(tag);h.update(struct.pack('>Q',len(raw)));h.update(raw)
@dataclass(frozen=True)
class Node:
 tag:str
 value:object
@dataclass(frozen=True)
class Reference:
 node:Node
 sha:str
 bytes:int
 tensors:int

def compile(value):
 tensors={};nbytes=0;ntensors=0
 def literal(h,x,key=False):
  if x is None:put(h,b'n');return Node('n',None)
  if type(x) is bool:put(h,b'b',b'1' if x else b'0');return Node('b',x)
  if type(x) is int:put(h,b'i',str(x).encode('ascii'));return Node('i',x)
  if type(x) is float:
   b=struct.pack('>d',x);put(h,b'f',b);return Node('f',b)
  if isinstance(x,str):
   b=x.encode('utf-8');put(h,b's',b);return Node('s',b)
  if isinstance(x,bytes):
   b=bytes(x);put(h,b'y',b);return Node('y',b)
  if isinstance(x,tuple):
   put(h,b'q',struct.pack('>Q',len(x)));return Node('q',tuple(literal(h,y,key) if key else visit(h,y) for y in x))
  raise HandoffError('unsupported literal/key')
 def visit(h,x):
  nonlocal nbytes,ntensors
  if isinstance(x,torch.Tensor):
   if x.layout!=torch.strided or x.is_quantized:raise HandoffError('dense native runtime tensor only')
   prior=tensors.get(id(x))
   if prior is None:
    chunks=tuple(bytes(memoryview(c)) for c in _tensor_chunks(x));inner=hashlib.sha256()
    for c in chunks:inner.update(c)
    payload=inner.digest();meta=(str(x.dtype),tuple(x.shape));prior=(meta,chunks,payload);tensors[id(x)]=prior;nbytes+=sum(map(len,chunks));ntensors+=1
   meta,chunks,payload=prior;put(h,b't',str(meta).encode('ascii')+b'\0'+payload);return Node('t',(meta,chunks))
  if isinstance(x,list):
   put(h,b'l',struct.pack('>Q',len(x)));return Node('l',tuple(visit(h,y) for y in x))
  if isinstance(x,dict):
   put(h,b'd',struct.pack('>Q',len(x)));keys=[]
   for k in x:
    kh=hashlib.sha256();literal(kh,k,True);keys.append((kh.digest(),k))
   keys.sort(key=lambda t:t[0])
   if len({keyid(k) for _,k in keys})!=len(keys):raise HandoffError('ambiguous exact typed dictionary keys')
   entries=[]
   for _,k in keys:
    literal(h,k,True);entries.append((keyid(k),k,visit(h,x[k])))
   return Node('ds' if all(type(k) is str for _,k in keys) else 'd',tuple(entries))
  return literal(h,x)
 h=hashlib.sha256(HEADER);node=visit(h,value);return Reference(node,h.hexdigest(),nbytes,ntensors)

def compare(ref,current):
 if type(ref) is not Reference:raise ValueError('exact immutable reference')
 info=dict(equal=True,reason=None,path=None,tensors=0,logical_bytes=0,scalar_leaves=0)
 path=[]
 def fail(reason):
  info.update(equal=False,reason=reason,path=[str(p) for p in path]);return False
 def scan_chunks(chunks,tensor):
  a=iter(chunks);b=iter(_tensor_chunks(tensor));x=y=None;ix=iy=0
  while True:
   if x is None or ix==len(x):x=next(a,None);ix=0;x=None if x is None else np.frombuffer(x,dtype='u1')
   if y is None or iy==len(y):y=next(b,None);iy=0;y=None if y is None else y.reshape(-1)
   if x is None or y is None:return x is None and y is None
   n=min(len(x)-ix,len(y)-iy)
   if not np.array_equal(x[ix:ix+n],y[iy:iy+n]):return False
   ix+=n;iy+=n
 def visit(n,x):
  tag=n.tag;v=n.value
  if tag=='t':
   if not isinstance(x,torch.Tensor) or x.layout!=torch.strided or x.is_quantized:return fail('tensor_type')
   if (str(x.dtype),tuple(x.shape))!=v[0]:return fail('tensor_dtype_shape')
   info['tensors']+=1;info['logical_bytes']+=x.numel()*x.element_size()
   return True if scan_chunks(v[1],x) else fail('tensor_exact_bits')
  if tag in ('q','l'):
   if (tag=='q' and not isinstance(x,tuple)) or (tag=='l' and not isinstance(x,list)) or len(x)!=len(v):return fail('sequence_type_length')
   for i,(y,z) in enumerate(zip(v,x,strict=True)):
    path.append(i)
    if not visit(y,z):return False
    path.pop()
   return True
  if tag in ('d','ds'):
   if not isinstance(x,dict) or len(x)!=len(v):return fail('map_type_length')
   if tag=='ds':
    if not all(type(k) is str for k in x):return fail('typed_map_keys')
    mapping=x
    for _,k,node in v:
     if k not in mapping:return fail('typed_map_keys')
     path.append(k)
     if not visit(node,mapping[k]):return False
     path.pop()
   else:
    keys={keyid(k):k for k in x}
    if len(keys)!=len(x):return fail('ambiguous_typed_map_keys')
    for kid,k,node in v:
     if kid not in keys:return fail('typed_map_keys')
     path.append(k)
     if not visit(node,x[keys[kid]]):return False
     path.pop()
   return True
  info['scalar_leaves']+=1
  if tag=='n':ok=x is None
  elif tag=='b':ok=type(x) is bool and x==v
  elif tag=='i':ok=type(x) is int and x==v
  elif tag=='f':ok=type(x) is float and struct.pack('>d',x)==v
  elif tag=='s':ok=isinstance(x,str) and x.encode('utf-8')==v
  elif tag=='y':ok=isinstance(x,bytes) and x==v
  else:raise HandoffError('unknown compiled tag')
  return True if ok else fail('scalar_exact_bits')
 visit(ref.node,current);return info
