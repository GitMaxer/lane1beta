"""Finite observed grammar + typed 64D transport, contains NO A↔B teaching map."""
from __future__ import annotations
from dataclasses import dataclass
import re,hashlib,json,math
import numpy as np
from source_panel import Source
ANGLE=.35
MODES=('stock','typed_cue','common_cue_sham','deranged_cue_sham')
VALUES=('17','29','43','61')
SYMBOLS=('oak','pine','maple','fir')
ROLES=('inner','outer');CONTEXTS=('Dawn','Night')
PATTERNS=(
 ('A',0,re.compile(rb'(?P<context>Dawn|Night) gauge: (?P<role>inner|outer) reads (?P<value>[0-9]{2})\. Name its class\.')),
 ('B',0,re.compile(rb'(?P<context>Dawn|Night) gauge: (?P<role>inner|outer) is (?P<value>[a-z]{2,12})\. Report its measure\.')),
 ('A',1,re.compile(rb'(?P<context>Dawn|Night) record: (?P<role>inner|outer) gauge shows (?P<value>[0-9]{2})\. Identify the class\.')),
 ('B',1,re.compile(rb'(?P<context>Dawn|Night) record: (?P<role>inner|outer) gauge marked (?P<value>[a-z]{2,12})\. State measured value\.')),
)
def req(v,m):
 if not v:raise RuntimeError(m)
@dataclass(frozen=True)
class Frame:
 dimension:str; role:str; value:str; context:str; template:int; value_span:tuple;role_span:tuple;context_span:tuple
 @property
 def key(self): return ('observed_property_'+self.dimension,self.role,self.value)
def parse(raw):
 req(type(raw)is bytes,'exact observed literal bytes')
 for dim,t,p in PATTERNS:
  z=p.fullmatch(raw)
  if z:
   val=z.group('value').decode('ascii')
   if val not in (VALUES if dim=='A'else SYMBOLS):return None
   return Frame(dim,z.group('role').decode('ascii'),val,z.group('context').decode('ascii'),t,z.span('value'),z.span('role'),z.span('context'))
 return None
def literal(raw):
 f=parse(raw);return None if f is None else (f.key,f.value_span,f.template)
def source_key(s):
 req(type(s)is Source,'exact literal Source')
 f=parse(s.raw);return None if f is None else f.key
def witnessed(s,ids,pieces):
 req(len(ids)==len(pieces)and b''.join(pieces)==b' '+s.raw,'exact actual source BPE bytes')
 f=parse(s.raw);req(f is not None,'observed property grammar')
 offsets=[];n=0
 for i,b in enumerate(pieces):offsets.append((n,n+len(b),i,ids[i]));n+=len(b)
 def span(rc):
  a,b=rc;hit=[(i,t)for l,r,i,t in offsets if l<b+1 and r>a+1];req(0<=a<b<=len(s.raw)and hit,'actual observed span')
  return dict(span=[a,b],literal=s.raw[a:b].decode('ascii'),sites=[i for i,t in hit],ids=[t for i,t in hit])
 row=span(f.value_span);row.update(template=f.template,role=f.role,dimension=f.dimension,observed_key=list(f.key),observed_role=span(f.role_span),observed_context=span(f.context_span),raw_sha=hashlib.sha256(s.raw).hexdigest(),authority='observed literal only; no counterpart')
 return row
def source_bpe(core,s):
 from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
 ids=tuple(core.encode_text(s.prompt));pieces=[bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids]
 return ids,witnessed(s,ids,pieces)
def hashed(key,n):
 b=hashlib.sha256(json.dumps(key,separators=(',',':'),ensure_ascii=True).encode()).digest()
 u=np.unpackbits(np.frombuffer(b,dtype=np.uint8))[:n].astype(np.float64);return (2*u-1)/math.sqrt(n)
def anchor(key,mode):
 req(mode in MODES and len(key)==3 and key[0]in ('observed_property_A','observed_property_B') and key[1]in ROLES,'exact observed typed key')
 dim=key[0][-1];val=key[2];roster=VALUES if dim=='A'else SYMBOLS
 req(val in roster,'known observed literal, not inferred hidden label')
 if mode=='common_cue_sham':return hashed(('common_property_source_directionless',),64)
 if mode=='deranged_cue_sham':val=roster[(roster.index(val)+1)%len(roster)]
 # 8 type, 8 role, 24 numerical smooth basis, 24 category basis.
 # Blocks have equal RMS channel budget. Opposite property block always zero.
 z=np.zeros(64,dtype=np.float64)
 z[:8]=hashed(('type',dim),8);z[8:16]=hashed(('role',key[1]),8)
 if dim=='A':
  # Fixed measurement scale (0 to100), no fit or teacher target.
  # All bounded angular frequencies in [0.25,1] preserve strictly decreasing
  # cosine with absolute measurement distance over the entire 0–100 interval.
  a=math.pi*int(val)/100.;angles=np.linspace(.25,1.,12,dtype=np.float64)*a
  z[16:40:2]=np.cos(angles)/math.sqrt(12);z[17:40:2]=np.sin(angles)/math.sqrt(12)
 else:z[40:64]=hashed(('observed_category',val),24)
 z/=np.linalg.norm(z)
 return z
def transport(q,key,mode):
 import torch
 req(mode in MODES and q.device.type=='cpu'and q.dtype==torch.float32 and q.shape==(64,)and bool(torch.isfinite(q).all()),'actual native CPU64')
 if mode=='stock':return q,dict(status='stock',angle=0.)
 x=q.detach().numpy().astype(np.float64);n=float(np.linalg.norm(x));req(n>1e-12,'nonzero actual native cue required')
 u=x/n;d=anchor(key,mode);t=d-(d@u)*u;tn=float(np.linalg.norm(t));req(tn>1e-8,'nondegenerate typed/sham tangent')
 y=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*t/tn)).astype(np.float32);yy=y.astype(np.float64);nn=float(np.linalg.norm(yy));angle=math.acos(float(np.clip((yy@u)/nn,-1,1)))
 req(abs(nn/n-1)<2e-6 and abs(angle-ANGLE)<2e-6,'actual typed and sham equal norm/angle')
 return torch.from_numpy(y),dict(status='transported',angle=angle,norm_before=n,norm_after=nn,anchor_sha=hashlib.sha256(d.tobytes()).hexdigest(),observed_dimension=key[0][-1],observed_key=list(key),authority='source-only observed property; opposite channel zero in typed or deranged anchor')
def install(g11):
 # Private process donor module, source file stays unchanged. Teacher panel
 # is deliberately not imported by this source-only module.
 g11.literal=literal;g11.source_key=source_key;g11.source_bpe=source_bpe;g11.transport=transport;g11.ARMS=MODES
