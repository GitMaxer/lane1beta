"""Exact fallback for non-builtin data structures and all omit requests."""
import hashlib,torch
from ziwago.organism.trainer_handoff import data_sha256,_tensor_chunks,HandoffError
try:
 from . import _canonical
except ImportError:
 _canonical=None

def leaf(v):
 if v.layout!=torch.strided or v.is_quantized:raise HandoffError('Only dense native runtime tensors can be fingerprinted')
 h=hashlib.sha256()
 for chunk in _tensor_chunks(v):h.update(memoryview(chunk))
 return str((str(v.dtype),tuple(v.shape))).encode('ascii')+b'\0'+h.digest()

def exact_sha256(value,*,omit_paths=(),return_backend=False):
 omit=tuple(omit_paths)
 if omit:out=data_sha256(value,omit_paths=omit);backend='reference_omit'
 elif _canonical is None:out=data_sha256(value);backend='reference_unavailable'
 else:
  try:out=_canonical.digest(value,leaf,torch.Tensor);backend='c_exact'
  except _canonical.Unsupported:out=data_sha256(value);backend='reference_unsupported'
 return (out,backend) if return_backend else out
