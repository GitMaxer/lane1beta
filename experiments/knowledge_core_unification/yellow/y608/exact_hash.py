"""Detached per-call parallel leaf hashing, exact trainer-handoff v1 digest.
No cross-call tensor/state cache, no omitted path by default, no owner mutation
or asynchronous authority. Only large unflagged contiguous CPU leaf hashes
may be computed on two bounded workers. Canonical typed framing unchanged.
"""
import hashlib,struct
from concurrent.futures import ThreadPoolExecutor
import torch
from ziwago.organism.trainer_handoff import _tensor_chunks,HandoffError
THRESHOLD=16*1024*1024

def leaf_digest(child):
 h=hashlib.sha256()
 for chunk in _tensor_chunks(child):h.update(memoryview(chunk))
 return h.digest()

def eligible(child):
 return (child.layout==torch.strided and not child.is_quantized and child.device.type=='cpu' and child.is_contiguous() and not child.is_neg() and not child.is_conj() and child.numel()*child.element_size()>=THRESHOLD)

def exact_sha256(value,*,omit_paths=(),workers=2):
 if type(workers) is not int or workers not in (1,2):raise ValueError('fixed bounded one/two worker count')
 omitted={tuple(p) for p in omit_paths};seen_omissions=set();tensor_hashes={};large={};string_key_hashes={}
 def collect(child,path):
  if path in omitted:return
  if isinstance(child,torch.Tensor):
   if eligible(child):large[id(child)]=child
  elif isinstance(child,(tuple,list)):
   for i,x in enumerate(child):collect(x,path+(i,))
  elif isinstance(child,dict):
   for k,x in child.items():collect(x,path+(k,))
 if workers==2:
  collect(value,())
  if len(large)>=2:
   # Old/new hashes never overlap across boundaries; pool joins before return.
   # Repeated aliases preserve exact logical-view leaf hashing, per object ID.
   with ThreadPoolExecutor(max_workers=2) as pool:
    for key,h in zip(large,pool.map(leaf_digest,large.values()),strict=True):tensor_hashes[key]=h
 def put(h,tag,raw=b''):
  h.update(tag);h.update(struct.pack('>Q',len(raw)));h.update(raw)
 def visit(h,child,path,*,key=False):
  if not key and path in omitted:
   seen_omissions.add(path)
   if not isinstance(child,torch.Tensor):raise HandoffError(f'Omitted runtime path is not a tensor: {path!r}')
   put(h,b'x')
  elif child is None:put(h,b'n')
  elif type(child) is bool:put(h,b'b',b'1' if child else b'0')
  elif type(child) is int:put(h,b'i',str(child).encode('ascii'))
  elif type(child) is float:put(h,b'f',struct.pack('>d',child))
  elif isinstance(child,str):put(h,b's',child.encode('utf-8'))
  elif isinstance(child,bytes):put(h,b'y',child)
  elif isinstance(child,torch.Tensor) and not key:
   if child.layout!=torch.strided or child.is_quantized:raise HandoffError('Only dense native runtime tensors can be fingerprinted')
   dg=tensor_hashes.get(id(child))
   if dg is None:dg=leaf_digest(child);tensor_hashes[id(child)]=dg
   put(h,b't',str((str(child.dtype),tuple(child.shape))).encode('ascii')+b'\0'+dg)
  elif isinstance(child,tuple) or (not key and isinstance(child,list)):
   put(h,b'q' if isinstance(child,tuple) else b'l',struct.pack('>Q',len(child)))
   for i,x in enumerate(child):visit(h,x,path+(i,),key=key)
  elif isinstance(child,dict) and not key:
   put(h,b'd',struct.pack('>Q',len(child)));keys=[]
   for k in child:
    kd=string_key_hashes.get(k) if type(k) is str else None
    if kd is None:
     kh=hashlib.sha256();visit(kh,k,(),key=True);kd=kh.digest()
     if type(k) is str and len(string_key_hashes)<4096:string_key_hashes[k]=kd
    keys.append((kd,k))
   for _,k in sorted(keys,key=lambda pair:pair[0]):
    visit(h,k,(),key=True);visit(h,child[k],path+(k,))
  else:raise HandoffError(f'Unsupported runtime data type at {path!r}: {type(child).__name__}')
 h=hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0');visit(h,value,())
 if seen_omissions!=omitted:raise HandoffError('Not every declared module tensor exists in the exact runtime snapshot')
 return h.hexdigest()
