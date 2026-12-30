"""Prospective actual native source-bound symmetric orthogonal decoder projection.
Frozen HDC06 original remains separate. Current selected source is revalidated;
no answer, external logits, teacher or held labels accessible to transform.
"""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from proposal import SourceScope
from native_flat_scope import require,t_sha
from native_context_map import CODE_SEED,typed_mask
from involutive_binding import make
from ziwago.cortex.spiking_language import SpikingLanguageLoop
MODES=('raw','typed_sign','inv_shared','inv_typed')
REFERENCE_CONTEXT='north archive'

def transform_spec(dim,role,context,operation,mode):
 require(mode in MODES,'involution arm')
 if mode=='raw' or (mode!='inv_shared' and context==REFERENCE_CONTEXT):return torch.arange(dim),torch.ones(dim,dtype=torch.int8)
 if mode=='typed_sign':
  a=typed_mask(dim,role,context,operation,'typed');b=typed_mask(dim,role,REFERENCE_CONTEXT,operation,'typed');return torch.arange(dim),a*b
 scope=('global coordinate sham',)if mode=='inv_shared'else ('role',role,'context',context,'operation',operation)
 t=make(CODE_SEED,dim,scope,'swap')
 return torch.from_numpy(t.index.copy()),torch.from_numpy(t.signs.copy())

@torch.no_grad()
def rebase_common(core):
 loop=core.spiking_language_loop;w=loop.w_projector;idx,sign=transform_spec(loop.d_features,'giver',REFERENCE_CONTEXT,'partner','inv_shared');idx=idx.to(w.device);sign=sign.to(w)
 old=w.detach().clone();before=t_sha(old);w.copy_(old.index_select(0,idx)*sign[:,None]);require(torch.equal(w.index_select(0,idx)*sign[:,None],old),'exact common rebase inverse')
 return dict(old_w_sha=before,new_w_sha=t_sha(w),inverse_exact=True,index_sha=t_sha(idx),sign_sha=t_sha(sign))

class NativeInvolution:
 def __init__(self,core,bridge,mode,context_override=None):
  require(mode in MODES and (context_override is None or mode=='inv_typed'),'prospective source transform arm')
  self.core=core;self.bridge=bridge;self.mode=mode;self.context_override=context_override;self.summary={};self.cache={}
 @contextmanager
 def scope(self):
  c=self.core;loop=c.spiking_language_loop;old_bind=SourceScope.bind_selected;old_decoder=SpikingLanguageLoop.decoder_input;selected=None
  require(getattr(loop,'decoder_axis',None)is None,'involution transpose requires identity original axis')
  def bind(source,owner,proposal,actual_selected):
   nonlocal selected
   result=old_bind(source,owner,proposal,actual_selected)
   if owner is c:
    call=self.bridge.active
    require(call is not None and source.declaration.source_id==call.source_id and proposal.qualification=='source_only'and proposal.slot_permit is None,'unbound native involution source')
    require(source.validate_current(c,proposal)and source.resolve_selected(c,actual_selected)is proposal,'current selected involution receipt')
    selected=(source,proposal,actual_selected)
   return result
  def decoder(owner,vector):
   raw=old_decoder(owner,vector)
   if owner is not loop:return raw
   require(raw is vector and getattr(owner,'decoder_axis',None)is None and vector.shape[-1]==owner.d_features,'native physical feature geometry')
   call=self.bridge.active;sid=None if call is None else call.source_id;valid=False
   if selected is not None and call is not None:
    source,p,actual=selected
    valid=(source.declaration.source_id==sid and call.proposal is p and call.selected is actual and source.validate_current(c,p) and source.resolve_selected(c,actual)is p)
   receipt=self.summary.setdefault(str(sid),dict(admitted=0,unbound=0,transform_sha=None))
   if not valid:
    receipt['unbound']+=1
    if self.mode!='inv_shared':return raw
    context='global';role='global';operation='global'
   else:context=p.context.identity;role=p.cue.role;operation=p.operation
   if self.context_override is not None:context=self.context_override.get(context,context)
   key=(role,context,operation,owner.d_features,str(vector.device),str(vector.dtype));spec=self.cache.get(key)
   if spec is None:
    idx,sign=transform_spec(owner.d_features,role,context,operation,self.mode);idx=idx.to(vector.device);sign=sign.to(vector);spec=(idx,sign);self.cache[key]=spec
    require(torch.equal(idx[idx],torch.arange(owner.d_features,device=idx.device))and torch.equal(sign[idx],sign),'self-adjoint orthogonal transform')
    z=raw.index_select(-1,idx)*sign;require(torch.equal(z.index_select(-1,idx)*sign,raw),'actual physical inverse')
   idx,sign=spec;sha=t_sha(idx)+':'+t_sha(sign)
   if receipt['transform_sha']is None:receipt.update(transform_sha=sha,literal_context=p.context.identity if valid else None,applied_context=context,role=role,operation=operation,source_revision=p.context.revision if valid else None)
   require(receipt['transform_sha']==sha,'source transform changed within arm')
   if valid:receipt['admitted']+=1
   else:receipt['common_reparameterized']=receipt.get('common_reparameterized',0)+1
   return raw.index_select(-1,idx)*sign
  with patch.object(SourceScope,'bind_selected',bind),patch.object(SpikingLanguageLoop,'decoder_input',decoder):yield self
