"""Opt-in actual source-qualified Mesh transport, original CA3/proposal unchanged."""
from contextlib import contextmanager
from unittest.mock import patch
import json,math
import torch
import numpy as np
import shared_stable_bridge as sb
from proposal import SourceScope,ANGLE
from native_flat_scope import require,t_sha
from native_identity_map import ANCHOR
from simplex_transport import Atlas
MODES=('stock','simplex','common')

def source_key(identity,role,context,operation):
 return json.dumps([identity,role,context,operation],separators=(',',':'),ensure_ascii=True)

def apply_geometry(x,stock,changed,atlas,key,mode):
 require(mode in MODES and x.shape==(64,)and x.device.type=='cpu'and x.dtype==torch.float32 and stock.shape==x.shape,'bounded current FP32 CPU source transport')
 if mode=='stock'or not changed:return stock,changed,'stock' if mode=='stock'else 'stock_support_refusal'
 try:y=atlas.transport(x.detach().numpy(),key,mode=='common')
 except ValueError:return stock,changed,'simplex_support_refusal'
 q=torch.from_numpy(y).to(x);n=float(x.norm());cos=float(torch.dot(torch.nn.functional.normalize(x,dim=0),torch.nn.functional.normalize(q,dim=0)));require(abs(float(q.norm())-n)<=2e-6*max(1.,n)and abs(cos-math.cos(atlas.angle))<=2e-6,'matched actual simplex transport angle/norm');return q,True,'transported'

class NativeSimplexMesh:
 def __init__(self,core,bridge,mode,seed,keys):
  require(mode in MODES and bridge.core is core and bridge.mode=='context'and type(keys)is tuple and len(keys)==2 and len(set(keys))==2,'fixed observed source mesh types');self.core=core;self.bridge=bridge;self.mode=mode;self.atlas=Atlas(seed+73,64,keys,angle=ANGLE);self.receipts=[]
 @contextmanager
 def scope(self):
  core=self.core;bridge=self.bridge;old_bind=SourceScope.bind_selected;old_mix=sb.mix_native;selected=None
  def bind(src,owner,p,x):
   nonlocal selected
   result=old_bind(src,owner,p,x)
   if owner is core:
    call=bridge.active;require(call is not None and src.declaration.source_id==call.source_id and src.validate_current(core,p)and src.resolve_selected(core,x)is p,'current owned source proposal');selected=(src,p,x)
   return result
  def mix(x,residual,mode):
   stock,changed=old_mix(x,residual,mode);call=bridge.active
   if call is None or selected is None:return stock,changed
   src,p,actual=selected
   require(call.proposal is p and call.selected is actual and src.declaration.source_id==call.source_id and src.validate_current(core,p)and src.resolve_selected(core,actual)is p and residual is p.context_residual64 and p.qualification=='source_only','current actual source mix ownership')
   key=source_key(p.cue.identity,p.cue.role,p.context.identity,p.operation)
   if p.cue.identity==ANCHOR:y,used,reason=stock,changed,'anchored_A_exact'
   elif key not in self.atlas.sources:y,used,reason=stock,changed,'unregistered_source_exact_stock'
   else:y,used,reason=apply_geometry(x,stock,changed,self.atlas,key,self.mode)
   receipt=dict(source=call.source_id,position=call.pos,key=key,mode=self.mode,reason=reason,changed=used,raw_sha=t_sha(x),stock_sha=t_sha(stock),delivered_sha=t_sha(y),norm_before=float(x.norm()),norm_after=float(y.norm()),cosine=float(torch.dot(torch.nn.functional.normalize(x,dim=0),torch.nn.functional.normalize(y,dim=0))))
   self.receipts.append(receipt);return y,used
  with patch.object(SourceScope,'bind_selected',bind),patch.object(sb,'mix_native',mix):yield self
