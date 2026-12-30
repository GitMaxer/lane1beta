"""Actual-source identity × context MAP factor, anchored to common-A identity."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from proposal import SourceScope
from native_flat_scope import require,t_sha
from native_context_map import atom,typed_mask
from ziwago.cortex.spiking_language import SpikingLanguageLoop
MODES=('context_only','identity_context')
ANCHOR='Mia'

def identity_mask(dim,role,context,operation,identity,mode):
 require(mode in MODES and type(identity)is str and bool(identity),'identity binding')
 base=typed_mask(dim,role,context,operation,'typed')
 if mode=='context_only' or identity==ANCHOR:return base
 return base*atom(dim,'source-cue-identity',identity)*atom(dim,'source-cue-identity',ANCHOR)

class NativeIdentityMAP:
 def __init__(self,core,bridge,mode,identity_override=None):
  require(mode in MODES and (identity_override is None or mode=='identity_context'),'identity MAP arm');self.core=core;self.bridge=bridge;self.mode=mode;self.identity_override=identity_override;self.summary={};self.cache={}
 @contextmanager
 def scope(self):
  c=self.core;loop=c.spiking_language_loop;old_bind=SourceScope.bind_selected;old_decoder=SpikingLanguageLoop.decoder_input;selected=None
  require(getattr(loop,'decoder_axis',None)is None,'identity MAP transpose requires identity original axis')
  def bind(source,owner,proposal,actual_selected):
   nonlocal selected
   result=old_bind(source,owner,proposal,actual_selected)
   if owner is c:
    call=self.bridge.active;require(call is not None and source.declaration.source_id==call.source_id and proposal.qualification=='source_only'and proposal.slot_permit is None,'unbound native identity source')
    require(source.validate_current(c,proposal)and source.resolve_selected(c,actual_selected)is proposal,'current selected identity receipt');selected=(source,proposal,actual_selected)
   return result
  def decoder(owner,vector):
   raw=old_decoder(owner,vector)
   if owner is not loop:return raw
   require(raw is vector and getattr(owner,'decoder_axis',None)is None and vector.shape[-1]==owner.d_features,'native physical geometry')
   call=self.bridge.active;sid=None if call is None else call.source_id;valid=False
   if selected is not None and call is not None:
    source,p,actual=selected;valid=(source.declaration.source_id==sid and call.proposal is p and call.selected is actual and source.validate_current(c,p) and source.resolve_selected(c,actual)is p)
   receipt=self.summary.setdefault(str(sid),dict(admitted=0,unbound=0,mask_sha=None))
   if not valid:receipt['unbound']+=1;return raw
   identity=p.cue.identity;context=p.context.identity;role=p.cue.role;operation=p.operation
   applied=self.identity_override.get(identity,identity)if self.identity_override is not None else identity
   key=(role,context,operation,applied,owner.d_features,str(vector.device),str(vector.dtype));mask=self.cache.get(key)
   if mask is None:mask=identity_mask(owner.d_features,role,context,operation,applied,self.mode).to(vector);self.cache[key]=mask;require(torch.equal(raw*mask*mask,raw),'actual identity inverse')
   sha=t_sha(mask)
   if receipt['mask_sha']is None:receipt.update(mask_sha=sha,literal_context=context,literal_identity=identity,applied_identity=applied,role=role,operation=operation,source_revision=p.cue.revision)
   require(receipt['mask_sha']==sha,'identity source transform changed');receipt['admitted']+=1;return raw*mask
  with patch.object(SourceScope,'bind_selected',bind),patch.object(SpikingLanguageLoop,'decoder_input',decoder):yield self
