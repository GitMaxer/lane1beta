"""Opt-in scoped MAP role/context transform of actual native physical decoder.
Never writes answers, logits, fact authority or native defaults.
"""
from contextlib import contextmanager
from unittest.mock import patch
import hashlib,json
import numpy as np
import torch
from proposal import SourceScope
from native_flat_scope import require,t_sha
from ziwago.cortex.spiking_language import SpikingLanguageLoop

CODE_SEED=8920001

def atom(dim,domain,literal):
 h=hashlib.sha256(json.dumps([CODE_SEED,dim,domain,literal],ensure_ascii=False,separators=(',',':')).encode()).digest()
 r=np.random.default_rng(int.from_bytes(h[:16],'little'));return torch.from_numpy((r.integers(0,2,dim,dtype=np.int8)*2-1).copy())

def typed_mask(dim,role,context,operation,mode):
 require(mode in ('typed','shared','raw'),'MAP mode')
 if mode=='raw':return torch.ones(dim,dtype=torch.int8)
 if mode=='shared':context='constant-sham'
 return atom(dim,'role',role)*atom(dim,'context',context)*atom(dim,'operation',operation)

class NativeMAP:
 def __init__(self,core,bridge,mode,swap=None):
  require(mode in ('typed','shared','raw') and (swap is None or mode=='typed'),'MAP arm')
  self.core=core;self.bridge=bridge;self.mode=mode;self.swap=swap;self.summary={};self.cache={}
 @contextmanager
 def scope(self):
  c=self.core;loop=c.spiking_language_loop;old_bind=SourceScope.bind_selected;old_decoder=SpikingLanguageLoop.decoder_input;selected=None
  require(getattr(loop,'decoder_axis',None)is None,'MAP transpose requires identity original axis')
  def bind(source,owner,proposal,actual_selected):
   nonlocal selected
   result=old_bind(source,owner,proposal,actual_selected)
   if owner is c:
    call=self.bridge.active
    require(call is not None and source.declaration.source_id==call.source_id and proposal.qualification=='source_only' and proposal.slot_permit is None,'unbound native MAP source')
    require(source.validate_current(c,proposal)and source.resolve_selected(c,actual_selected)is proposal,'current selected MAP receipt')
    selected=(source,proposal,actual_selected)
   return result
  def decoder(owner,vector):
   raw=old_decoder(owner,vector)
   if owner is not loop:return raw
   require(raw is vector and getattr(owner,'decoder_axis',None)is None and vector.shape[-1]==owner.d_features,'native physical feature geometry')
   call=self.bridge.active;sid=None if call is None else call.source_id
   valid=False
   if selected is not None and call is not None:
    source,p,actual=selected
    valid=(source.declaration.source_id==sid and call.proposal is p and call.selected is actual and source.validate_current(c,p) and source.resolve_selected(c,actual)is p)
   if not valid:
    self.summary.setdefault(str(sid),dict(admitted=0,unbound=0,mask_sha=None))['unbound']+=1
    return raw
   context=p.context.identity;role=p.cue.role;operation=p.operation
   if self.swap is not None:context=self.swap.get(context,context)
   key=(role,context,operation,owner.d_features,str(vector.device),str(vector.dtype));mask=self.cache.get(key)
   if mask is None:mask=typed_mask(owner.d_features,role,context,operation,self.mode).to(vector);self.cache[key]=mask
   receipt=self.summary.setdefault(str(sid),dict(admitted=0,unbound=0,mask_sha=None))
   if receipt["mask_sha"] is None:receipt.update(mask_sha=t_sha(mask),literal_context=p.context.identity,applied_context=context,role=role,operation=operation,source_revision=p.context.revision)
   require(receipt['mask_sha']==t_sha(mask),'source transform changed within arm')
   receipt['admitted']+=1
   return raw*mask
  with patch.object(SourceScope,'bind_selected',bind),patch.object(SpikingLanguageLoop,'decoder_input',decoder):yield self
