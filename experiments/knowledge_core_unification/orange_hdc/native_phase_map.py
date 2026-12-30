"""Observed generation-position MAP factor, not target EOS or output mask."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from proposal import SourceScope
from native_flat_scope import require,t_sha
from native_context_map import atom
from native_identity_map import identity_mask
from ziwago.cortex.spiking_language import SpikingLanguageLoop
MODES=('identity_context','identity_phase')

def phase_mask(dim,role,context,operation,identity,pos,mode):
 require(mode in MODES and type(pos)is int and pos>=0,'actual generation position')
 base=identity_mask(dim,role,context,operation,identity,'identity_context')
 if mode=='identity_context' or pos==0:return base
 return base*atom(dim,'generation-position',str(min(pos,4)))*atom(dim,'generation-position','0')

class NativePhaseMAP:
 def __init__(self,core,bridge,mode,phase_override=None):
  require(mode in MODES and (phase_override is None or mode=='identity_phase'),'observed generation binding');self.core=core;self.bridge=bridge;self.mode=mode;self.phase_override=phase_override;self.summary={};self.cache={}
 @contextmanager
 def scope(self):
  c=self.core;loop=c.spiking_language_loop;old_bind=SourceScope.bind_selected;old_decoder=SpikingLanguageLoop.decoder_input;selected=None
  require(getattr(loop,'decoder_axis',None)is None,'phase MAP transpose requires identity original axis')
  def bind(source,owner,proposal,actual_selected):
   nonlocal selected
   result=old_bind(source,owner,proposal,actual_selected)
   if owner is c:
    call=self.bridge.active;require(call is not None and source.declaration.source_id==call.source_id and proposal.qualification=='source_only'and proposal.slot_permit is None,'unbound native phase source');require(source.validate_current(c,proposal)and source.resolve_selected(c,actual_selected)is proposal,'current selected phase source');selected=(source,proposal,actual_selected)
   return result
  def decoder(owner,vector):
   raw=old_decoder(owner,vector)
   if owner is not loop:return raw
   require(raw is vector and getattr(owner,'decoder_axis',None)is None and vector.shape[-1]==owner.d_features,'native physical geometry')
   call=self.bridge.active;sid=None if call is None else call.source_id;pos=0 if call is None else call.pos;valid=False
   if selected is not None and call is not None:
    source,p,actual=selected;valid=(source.declaration.source_id==sid and call.proposal is p and call.selected is actual and source.validate_current(c,p) and source.resolve_selected(c,actual)is p)
   receipt=self.summary.setdefault(f'{sid}:position{pos}',dict(admitted=0,unbound=0,mask_sha=None))
   if not valid:receipt['unbound']+=1;return raw
   require(type(pos)is int and pos>=0 and len(call.prefix)==pos,'phase must be actual received prefix position')
   identity=p.cue.identity;context=p.context.identity;role=p.cue.role;operation=p.operation;applied=self.phase_override.get(pos,pos)if self.phase_override is not None else pos
   key=(role,context,operation,identity,applied,owner.d_features,str(vector.device),str(vector.dtype));mask=self.cache.get(key)
   if mask is None:mask=phase_mask(owner.d_features,role,context,operation,identity,applied,self.mode).to(vector);self.cache[key]=mask;require(torch.equal(raw*mask*mask,raw),'actual phase inverse')
   sha=t_sha(mask)
   if receipt['mask_sha']is None:receipt.update(mask_sha=sha,literal_context=context,literal_identity=identity,position=pos,applied_position=applied,role=role,operation=operation,source_revision=p.cue.revision)
   require(receipt['mask_sha']==sha,'source phase changed within receipt');receipt['admitted']+=1;return raw*mask
  with patch.object(SourceScope,'bind_selected',bind),patch.object(SpikingLanguageLoop,'decoder_input',decoder):yield self
