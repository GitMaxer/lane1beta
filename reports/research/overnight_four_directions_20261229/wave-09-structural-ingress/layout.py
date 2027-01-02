"""Research-only lossless literal view. Reuses native BPE and ordered binding."""
import hashlib
import regex
import unicodedata
import numpy as np
import torch
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER,_GPT2_PAT,_bpe_encode_piece,_worker_bpe_state
from ziwago.cognition.language.query_preparation import _ordered_bind
def digest(b):return hashlib.sha256(b).hexdigest()
def raw(vocab,ids):
 out=bytearray()
 for i in ids:
  if type(i) is not int or i not in vocab or i==50256:raise ValueError('invalid sensory BPE')
  out.extend(_GPT2_BYTE_DECODER[c] for c in vocab[i])
 return bytes(out)
def exact(s):
 if not isinstance(s,str):raise TypeError('expected text')
 v,m,c=_worker_bpe_state();pieces=_GPT2_PAT.findall(s)
 if ''.join(pieces)!=s:raise ValueError('incomplete BPE coverage')
 return [t for p in pieces for t in _bpe_encode_piece(p,v,m,c)]
def view(core,text):
 if not isinstance(text,str) or not text.strip():raise ValueError('empty literal source unsupported')
 source=text.encode('utf-8','strict');ids=exact(' '+text)
 assert raw(core._id_to_token_raw,ids)==b' '+source
 return dict(source_sha=digest(source),source_hex=source.hex(),prefix_hex='20',ids=ids,stock_ids=core.encode_text(text))
def verify(core,text,r):
 try:return view(core,text)==r
 except (TypeError,ValueError,KeyError,AssertionError):return False
def pieces(text):
 """Coarse lexical spans; every layout/symbol grapheme retains separate position."""
 out=[]
 for g in regex.findall(r'\X',text):
  kind='space' if g.isspace() else 'lexical' if any(unicodedata.category(c)[0] in ('L','N','M') for c in g) else 'symbol'
  if kind=='lexical' and out and out[-1][0]==kind:out[-1]=(kind,out[-1][1]+g)
  else:out.append((kind,g))
 assert ''.join(x[1] for x in out)==text
 return out
def ordered_layout(core,ids,native):
 # Segmentation invariant: reconstruct exact bytes first, then deterministic
 # coarse spans. No role semantics are assigned to individual graphemes.
 b=raw(core._id_to_token_raw,ids);text=b.decode('utf-8','strict')
 if not text.startswith(' ') or not text[1:].strip():raise ValueError('invalid literal prefix')
 vectors=[];rec=[];offset=0
 for kind,s in pieces(text):
  sub=exact(s);assert raw(core._id_to_token_raw,sub)==s.encode('utf-8')
  v=torch.stack([torch.nn.functional.normalize(core.get_vec64(i).to(native),dim=0) for i in sub]).mean(0)
  vectors.append(torch.nn.functional.normalize(v,dim=0))
  width=len(s.encode('utf-8'));rec.append(dict(kind=kind,span_hex=s.encode().hex(),start=offset,end=offset+width,ids=sub));offset+=width
 assert offset==len(b)
 q=_ordered_bind(torch.stack(vectors).detach().cpu().numpy())
 return torch.as_tensor(q,dtype=native.dtype,device=native.device),rec
