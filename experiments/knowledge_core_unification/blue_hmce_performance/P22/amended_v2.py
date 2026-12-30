"""G13e additive mechanical v2 actual teacher source timing and pre-prediction authority.
No prediction-credit bypass/discard, no target selection, same native spiking writer.
"""
from __future__ import annotations
import contextlib,functools
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import hook,digest
from chronology_spiking_acquisition import RouteRefused,assert_source_authority,teacher_route_guard
from ziwago.app.data import TokenizedDialogPair
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit

class ActualTeacherSourceScope:
 """At actual inner native train call, retain legitimate Pair stimulus ID ownership.
 Actual native decode and actual encode before actual clause selection; no inferred IDs.
 """
 def __init__(self,core,source,emit):self.core=core;self.source=source;self.emit=emit;self.active=False;self.pair=None;self.ids_ref=None;self.count=0;self.receipt=None
 @contextlib.contextmanager
 def scope(self):
  c=self.core;oldtrain=c._train_wave_with_neuromodulator_reward;oldprepare=c._prepare_language_query
  @functools.wraps(oldtrain)
  def train(pairs,*a,**kw):
   try:
    require(not self.active and len(pairs)==1 and isinstance(pairs[0],TokenizedDialogPair),'one actual native teacher source Pair');p=pairs[0];require(p.split=='train'and p.source_dataset.endswith('/'+self.source['source_id'])and list(p.stimulus_ids)==self.source['bpe']['ids'],'actual consumed native Pair source IDs and identity exact');require(c.decode_tokens(p.stimulus_ids).strip()==self.source['raw'],'actual native consumed Pair source decode exact');self.pair=p;self.ids_ref=p.stimulus_ids;self.active=True
   except(RuntimeError,KeyError,ValueError,TypeError,AttributeError)as e:raise RouteRefused('actual native Pair source preflight: '+str(e))
   try:return oldtrain(pairs,*a,**kw)
   finally:self.active=False;self.pair=None;self.ids_ref=None
  @functools.wraps(oldprepare)
  def prepare(prompt,q,*a,**kw):
   try:
    require(self.active and self.pair is not None and self.pair.stimulus_ids is self.ids_ref and self.count==0,'actual native live consumed Pair source ownership at prepare entry');actual=list(self.ids_ref);require(actual==self.source['bpe']['ids']and prompt==self.source['raw'] and c.decode_tokens(self.ids_ref).strip()==prompt,'actual decoded native prepare source matches consumed Pair');require(sha(prompt.encode())==self.source['raw_sha'],'actual source raw bytes');encoded=list(c.encode_text(prompt));require(encoded==actual,'actual native encode at prepare entry exactly equals consumed Pair input');self.count+=1;self.receipt=dict(source=self.source['source_id'],source_sha=self.source['raw_sha'],actual_pair_source_dataset=self.pair.source_dataset,actual_pair_stimulus_ids=actual,actual_native_encode_ids=encoded,actual_ids_sha=sha(canonical(actual).encode()),exact_native_decode=True,exact=True,phase='before_actual_clause_selection',target_input=False);self.emit(dict(stage='g13e_v2_actual_pair_source',**self.receipt))
   except(RuntimeError,KeyError,ValueError,TypeError,AttributeError)as e:raise RouteRefused('actual native prepare source preflight: '+str(e))
   return oldprepare(prompt,q,*a,**kw)
  with contextlib.ExitStack()as stack:
   stack.enter_context(hook(c,'_train_wave_with_neuromodulator_reward',train));stack.enter_context(hook(c,'_prepare_language_query',prepare));yield self

def prediction_quiescent(loop,operation):
 """Native existing refusal API only; never consume or discard credit artificially."""
 try:require_quiescent_prediction_credit(loop,operation);return True,None
 except RuntimeError as e:return False,str(e)

class PrePredictionScope:
 """Before original native `_language_token_components`, before any prediction credit.
 Keep the independent prewriter defense in runner; no writer target used here.
 """
 def __init__(self,core,source,ledger,memory,sc,events,prep_options,dedup_mode,pair_scope,emit):
  self.core=core;self.source=source;self.ledger=ledger;self.memory=memory;self.sc=sc;self.events=events;self.prep_options=prep_options;self.dedup_mode=dedup_mode;self.pair_scope=pair_scope;self.emit=emit;self.guards=[]
 @contextlib.contextmanager
 def scope(self):
  c=self.core;old=c._language_token_components
  @functools.wraps(old)
  def components(q,prefix,pos,*a,**kw):
   try:
    ok,reason=prediction_quiescent(c.spiking_language_loop,'G13e v2 pre-prediction route authority');require(ok,reason or 'actual native prior prediction credit not quiescent');require(self.pair_scope.receipt is not None and self.pair_scope.receipt['exact'] and self.pair_scope.active and self.pair_scope.pair is not None and self.pair_scope.pair.stimulus_ids is self.pair_scope.ids_ref and self.pair_scope.pair.source_dataset==self.pair_scope.receipt['actual_pair_source_dataset'] and self.pair_scope.pair.split=='train'and list(self.pair_scope.ids_ref)==self.source['bpe']['ids']and c.decode_tokens(self.pair_scope.ids_ref).strip()==self.source['raw'],'actual live consumed Pair preselection witness unchanged at prediction');dec=[r for r in self.sc if r['stage'] in ('chronology_decoder','chronology_decoder_stock')];require(len(dec)==1,'unique actual native decoder sum receipt');d=dec[0];require(self.dedup_mode=='stock'or d['stage']=='chronology_decoder','nonstock actual native two-pole decoder sum receipt');require(d['stage']=='chronology_decoder_stock'or(not d['modified']and d['native']['sha256']==d['actual']['sha256']),'actual native decoder unchanged');qsha=digest(q);require(list(q.shape)==d['actual']['shape']==[64]and str(q.dtype)=='torch.float32'and d['actual']['dtype']=='float32'and qsha==d['actual']['sha256'],'actual teacher component input q exact native decoder receipt');assert_source_authority(c.dendritic_plateau_readout,self.ledger,self.memory);proof=teacher_route_guard(self.source,self.sc,self.events,self.ledger,self.dedup_mode,self.prep_options);require(int(pos)==len(self.guards),'actual native teacher pre-prediction position sequence')
   except(RuntimeError,KeyError,ValueError,TypeError,AttributeError)as e:raise RouteRefused('actual pre-prediction source route authority: '+str(e))
   rec=dict(position=int(pos),native_prediction_credit_quiescent=True,actual_pair_source_sha=self.pair_scope.receipt['source_sha'],actual_teacher_q_sha=qsha,native_decoder_receipt_sha=d['actual']['sha256'],route=proof);self.guards.append(rec);self.emit(dict(stage='g13e_v2_pre_prediction_guard',**rec));return old(q,prefix,pos,*a,**kw)
  with hook(c,'_language_token_components',components):yield self
