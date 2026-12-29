"""Experimental fixed structural-detail residual, not an address or parser."""
import numpy as np
import torch
from layout import raw,pieces,exact,ordered_layout
from ziwago.cognition.language.query_preparation import _ordered_bind,ORDERED_BINDING_SEED
from torch.nn.functional import normalize
from position import SignedPowers

def detail_residual(core,ids,native):
 global_q,spans=ordered_layout(core,ids,native)
 text=raw(core._id_to_token_raw,ids).decode('utf-8','strict')[1:]
 # Preserve complete whitespace runs (including multiple spaces). The
 # lexical span count is a real observed coordinate, not semantic role.
 events=[];lex=0;offset=0;parts=[]
 for kind,s in pieces(text):
  if kind=='space' and parts and parts[-1][0]=='space':
   old=parts[-1];parts[-1]=(kind,old[1]+s)
  else:parts.append((kind,s))
 rng=np.random.default_rng(ORDERED_BINDING_SEED);perm=rng.permutation(64);sign=rng.choice([-1.,1.],64)
 powers=SignedPowers(perm,sign)
 for kind,s in parts:
  n=len(s.encode())
  if kind=='lexical':lex+=1
  elif kind=='symbol' or (kind=='space' and s!=' '):
   # Each actual grapheme in the run has a distinct occurrence in ordered bind.
   vv=[]
   for _,g in pieces(s):
    v=normalize(torch.stack([normalize(core.get_vec64(i).to(native),dim=0) for i in exact(g)]).mean(0),dim=0)
    vv.append(v.detach().cpu().numpy())
   v=_ordered_bind(np.stack(vv))
   v=powers.apply(v,lex)
   events.append(v)
  offset+=n
 assert offset==len(text.encode())
 if not events:return global_q,dict(events=0,spans=spans)
 d=torch.as_tensor(_ordered_bind(np.stack(events)),dtype=native.dtype,device=native.device)
 q=normalize(normalize(global_q,dim=0)+normalize(d,dim=0),dim=0)
 if float(q.norm())<=1e-8:raise ValueError('degenerate structural mix')
 return q,dict(events=len(events),spans=spans)
