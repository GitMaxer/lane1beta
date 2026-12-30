"""Source-evidence HDC namespace. No answer lookup, no EOS/logit mask."""
from contextlib import contextmanager
from unittest.mock import patch
from proposal import SourceScope
from native_flat_scope import require,t_sha
from native_context_map import atom
from native_identity_map import identity_mask
from ziwago.cortex.spiking_language import SpikingLanguageLoop
MODES=('identity_context','epistemic')

class NativeEpistemicMAP:
 def __init__(self,core,bridge,mode):
  require(mode in MODES,'epistemic mode');self.core=core;self.bridge=bridge;self.mode=mode;self.summary={};self.cache={}
 @contextmanager
 def scope(self):
  c=self.core;loop=c.spiking_language_loop;old_bind=SourceScope.bind_selected;old_decoder=SpikingLanguageLoop.decoder_input;selected=None
  require(getattr(loop,'decoder_axis',None)is None,'epistemic MAP transpose requires identity original axis')
  def bind(source,owner,proposal,actual_selected):
   nonlocal selected
   result=old_bind(source,owner,proposal,actual_selected)
   if owner is c:
    call=self.bridge.active;require(call is not None and source.declaration.source_id==call.source_id and proposal.qualification=='source_only'and proposal.slot_permit is None,'unbound native epistemic source');require(source.validate_current(c,proposal)and source.resolve_selected(c,actual_selected)is proposal,'current selected evidence source');selected=(source,proposal,actual_selected)
   return result
  def decoder(owner,vector):
   raw=old_decoder(owner,vector)
   if owner is not loop:return raw
   require(raw is vector and getattr(owner,'decoder_axis',None)is None and vector.shape[-1]==owner.d_features,'native physical geometry')
   call=self.bridge.active;sid=None if call is None else call.source_id;valid=False
   if selected is not None and call is not None:
    source,p,actual=selected;valid=(source.declaration.source_id==sid and call.proposal is p and call.selected is actual and source.validate_current(c,p) and source.resolve_selected(c,actual)is p)
   receipt=self.summary.setdefault(str(sid),dict(qualified=0,unqualified=0,unavailable=0,mask_sha=None,status=None))
   if not valid:
    if call is None or not call.preparation or call.preparation[0].get('bound'):
     receipt['unavailable']+=1;return raw
    q=self.bridge.declared[sid];actual_ids=tuple(call.preparation[0].get('actual_source_ids',()))
    require(actual_ids==tuple(c.encode_text(q.prompt))and bool(actual_ids),'actual unqualified BPE source continuity')
    status='UNQUALIFIED_SOURCE';identity=context=role=operation=None
   else:
    identity=p.cue.identity;context=p.context.identity;role=p.cue.role;operation=p.operation
    # Only independently qualified status is used; permit and evidence digest
    # never enter the vector. Verify current permit, release before return.
    status,permit=self.bridge.fact_registry.qualify(self.bridge.query_registry,p.cue,p.context,operation)
    if permit is not None:
     try:require(status=='QUALIFIED'and self.bridge.fact_registry.current(permit,self.bridge.query_registry,p.cue,p.context,operation),'stale fact-status diagnostic')
     finally:self.bridge.fact_registry.release(permit)
   qualified=valid and status=='QUALIFIED'
   if qualified:receipt['qualified']+=1
   else:receipt['unqualified']+=1
   if receipt['status']is None:receipt['status']=status
   else:require(receipt['status']==status,'evidence status changed during source arm')
   # Baseline: existing identity-context representation for witnessed source,
   # original raw fallback for unbound; no status influence on its geometry.
   if self.mode=='identity_context' and not valid:return raw
   unqualified=self.mode=='epistemic'and not qualified;key=('epistemic-unqualified',owner.d_features,str(vector.device),str(vector.dtype))if unqualified else(role,context,operation,identity,owner.d_features,str(vector.device),str(vector.dtype));mask=self.cache.get(key)
   if mask is None:
    mask=(atom(owner.d_features,'epistemic-source-availability','unqualified')if unqualified else identity_mask(owner.d_features,role,context,operation,identity,'identity_context')).to(vector);self.cache[key]=mask;require(torch.equal(raw*mask*mask,raw),'evidence physical inverse')
   sha=t_sha(mask)
   if receipt['mask_sha']is None:receipt.update(mask_sha=sha,literal_context=context,literal_identity=identity,epistemic_axis=unqualified)
   require(receipt['mask_sha']==sha,'epistemic transform changed within source');return raw*mask
  with patch.object(SourceScope,'bind_selected',bind),patch.object(SpikingLanguageLoop,'decoder_input',decoder):yield self
