"""Small reuse compatibility: qualified compact Walsh operator, exact raw signal.
No quantization/repack, no affine rank relaxation, no new source proof interpreter.
"""
from dataclasses import dataclass
import numpy as np
from ..hkb.hybrid_pages import HybridPage
from ..hkb.superposition import _field,TOL,values
from ..purple_compact_walsh_jan01.walsh import WalshCache,triangular
from .raw_page_session import RawAddressSession,SessionView
from .composition_batch import compose_many

@dataclass(frozen=True)
class RawLayoutView:
 width:int
 seed:int
 geo:str
 slots:tuple

def candidate(page,seed,cache):
 if type(page)is not HybridPage or cache.affine:raise ValueError('raw full geometry only')
 v=page.vector;view=RawLayoutView(len(v),seed,page.mode,page.slots)
 f,l=cache.get(view)
 if f is None:return None
 l=f.layout
 if not np.all(np.isfinite(v))or len(v)!=l.width:return None
 # Reuse source-independent exact integer Gram factor, *not* compact payload.
 x=v[l.start:];rhs=l.adjoint(x)
 lower=np.zeros((l.r,l.r));lower[np.tril_indices(l.r)]=np.frombuffer(f.lower,'<f8')
 y=triangular(lower,rhs,cache.backend)
 if not np.all(np.isfinite(y))or np.max(np.abs(l.forward(y)-x))>TOL:return None
 rows=np.column_stack((y.reshape(l.n,3),v[:l.n])).ravel()if page.mode=='hybrid'else y
 out={};i=0
 for s in page.slots:
  j=i+4*s.mask.bit_count();f=_field(s,rows[i:j])
  if f is None:return None
  out[s.key]=f;i=j
 return out

class CompatibilitySession(RawAddressSession):
 def __init__(self,interface,operator,audit=False):
  super().__init__(interface);self.operator=operator;self.audit=audit;self.fallbacks=0;self.audited=0;self.exact_fields=0;self.tolerant_fields=0
 def decode_page(self,p):
  try:r=candidate(p,self.m.seed,self.operator)
  except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):r=None
  if self.audit:
   ref=p.unbind(self.m.seed);self.audited+=1
   if r is not None and ref is not None and r.keys()==ref.keys():
    self.exact_fields+=sum(r[k]==ref[k]for k in r)
    self.tolerant_fields+=sum(np.max(np.abs(values(r[k])-values(ref[k])))<=TOL for k in r)
   if r is not None and ref is None:raise ValueError('raw candidate accepted stock invalid page')
  if r is None:
   self.fallbacks+=1;return p.unbind(self.m.seed)
  return r

def compose_compat(memory,theta,theta_sha,requests,operator,*,audit=False):
 s=CompatibilitySession(memory.interface,operator,audit);view=SessionView(memory.width,s)
 try:
  r=compose_many(view,theta,theta_sha,requests);assert s.finalize()
  return r|dict(metrics=r['metrics']|s.metrics()|dict(walsh_fallbacks=s.fallbacks,audited_pages=s.audited,exact_fields=s.exact_fields,tolerant_fields=s.tolerant_fields))
 finally:
  if not s.closed:s.finalize()
