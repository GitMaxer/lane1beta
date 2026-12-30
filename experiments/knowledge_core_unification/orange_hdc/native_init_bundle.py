"""Exact opt-in disposable native vocabulary initialization receiver."""
import weakref,threading,time
import torch
from fast_compact_tdr import FastTDRWindow,fast_pin,E
from compact_projector_init import folded_columns
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from osc_recognition import require

class NativeInitBundle:
 def __init__(self,e,ids,feature_dim=516):
  require(type(e)is E and feature_dim==516,'reviewed native encoder/feature geometry');self.window=FastTDRWindow(e,ids);self.encoder=weakref.ref(e);self.tid=threading.get_ident();self.ids=ids;self.lookup={t:i for i,t in enumerate(ids)};self.closed=False;self.broken=False;t=time.perf_counter();self.columns=folded_columns(self.window,e,feature_dim,batched=False);self.fold_s=time.perf_counter()-t;self.sha=data_sha256(self.columns)
 def _check(self,e):
  require(not self.closed and not self.broken and self.encoder()is e and threading.get_ident()==self.tid,'expired/foreign source bundle')
  try:
   self.window._check(e);require(data_sha256(self.columns)==self.sha and self.lookup=={t:i for i,t in enumerate(self.ids)}and self.ids==self.window.ids,'corrupt initialization bundle')
  except BaseException:self.broken=True;raise
 @torch.no_grad()
 def apply(self,loop,e,token_ids):
  require(type(loop)in (SpikingLanguageLoop,CoincidenceLanguageLoop) and type(token_ids)is tuple and all(type(t)is int and t>=0 for t in token_ids),'canonical native receiver/tokens');require(loop.d_features==516 and loop.w_projector.device.type=='cpu'and loop.w_projector.dtype==torch.float32 and loop.w_projector.shape==(516,len(loop.token_ids))and loop.token_to_col=={t:i for i,t in enumerate(loop.token_ids)},'exact receiver geometry')
  p=loop.token_code_provider;require(getattr(p,'__self__',None)is e and getattr(p,'__func__',None)is E.encode_token_id,'receiver bound to actual source encoder')
  if not loop.learning_enabled:return 0
  new=[t for t in dict.fromkeys(token_ids)if t not in loop.token_to_col]
  if not new:return 0
  require_quiescent_prediction_credit(loop,'compact native vocabulary growth');require(not loop.freeze_vocab_growth,'native vocabulary growth frozen');self._check(e);require(all(t in self.lookup for t in new),'uncompiled source token')
  positions=[self.lookup[t]for t in new];init=self.columns[:,positions];w=torch.cat((loop.w_projector,init.to(loop.w_projector.device)),dim=1);w=w/w.norm(dim=0,keepdim=True).clamp_min(1e-12);ids=list(loop.token_ids)+new;mapping={t:i for i,t in enumerate(ids)};count=loop.token_vsa_initialized_count+len(new);self._check(e)
  loop.w_projector=w;loop.token_ids=ids;loop.token_to_col=mapping;loop.token_vsa_initialized_count=count;return len(new)
 def close(self):self.closed=True;self.window.close()
