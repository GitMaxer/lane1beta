"""Exact logical data-tree equality for a detached independent before-image.
Matches data_sha256's typed logical-value semantics for supported trees.
No relying on version counters, tensor pointers, approximate equality, or
omitted fields. Refuses aliasing tensor storage (not an independent image).
"""
import struct
import numpy as np
import torch
from ziwago.organism.trainer_handoff import _tensor_chunks,HandoffError

def keyid(k):
 if k is None:return ('n',)
 if type(k) is bool:return ('b',k)
 if type(k) is int:return ('i',k)
 if type(k) is float:return ('f',struct.pack('>d',k))
 if isinstance(k,str):return ('s',k.encode('utf-8'))
 if isinstance(k,bytes):return ('y',bytes(k))
 if isinstance(k,tuple):return ('q',tuple(keyid(x) for x in k))
 raise HandoffError('unsupported runtime map key')

def compare(before,current):
 info=dict(equal=True,reason=None,path=None,tensors=0,logical_bytes=0,scalar_leaves=0)
 def fail(reason,path):
  info.update(equal=False,reason=reason,path=[str(p) for p in path]);return False
 def visit(a,b,path):
  if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):
   if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor):return fail('tensor_type',path)
   if a.layout!=torch.strided or b.layout!=torch.strided or a.is_quantized or b.is_quantized:raise HandoffError('dense runtime tensor only')
   if a.dtype!=b.dtype or tuple(a.shape)!=tuple(b.shape):return fail('tensor_dtype_shape',path)
   if a.numel() and a.device==b.device and a.untyped_storage().data_ptr()==b.untyped_storage().data_ptr():return fail('aliased_before_image',path)
   info['tensors']+=1;info['logical_bytes']+=a.numel()*a.element_size()
   # Compare logical byte stream across potentially different chunk
   # boundaries of contiguous and strided materializations.
   ia=iter(_tensor_chunks(a));ib=iter(_tensor_chunks(b));x=y=None;ix=iy=0
   while True:
    if x is None or ix==len(x):x=next(ia,None);ix=0;x=None if x is None else x.reshape(-1)
    if y is None or iy==len(y):y=next(ib,None);iy=0;y=None if y is None else y.reshape(-1)
    if x is None or y is None:return True if x is None and y is None else fail('tensor_exact_bits',path)
    n=min(len(x)-ix,len(y)-iy)
    if not np.array_equal(x[ix:ix+n],y[iy:iy+n]):return fail('tensor_exact_bits',path)
    ix+=n;iy+=n
  if isinstance(a,dict) or isinstance(b,dict):
   if not isinstance(a,dict) or not isinstance(b,dict):return fail('map_type',path)
   aa={keyid(k):k for k in a};bb={keyid(k):k for k in b}
   if len(aa)!=len(a) or len(bb)!=len(b):raise HandoffError('ambiguous exact typed dictionary keys')
   if aa.keys()!=bb.keys():return fail('typed_map_keys',path)
   for k,x in aa.items():
    if not visit(a[x],b[bb[k]],path+(x,)):return False
   return True
  if isinstance(a,(tuple,list)) or isinstance(b,(tuple,list)):
   if isinstance(a,tuple)!=isinstance(b,tuple) or isinstance(a,list)!=isinstance(b,list) or len(a)!=len(b):return fail('sequence_type_length',path)
   for i,(x,y) in enumerate(zip(a,b,strict=True)):
    if not visit(x,y,path+(i,)):return False
   return True
  info['scalar_leaves']+=1
  if keyid(a)!=keyid(b):return fail('scalar_exact_bits',path)
  return True
 visit(before,current,());return info
