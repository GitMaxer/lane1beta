"""Prospective actual source-current same-hop gain; pinned donor guard."""
from pathlib import Path
import hashlib,importlib.util,sys,os
from contextlib import contextmanager
from unittest.mock import patch
import torch
from proposal import SourceScope
from native_flat_scope import require,t_sha
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_PREDICTIONS

PIN='5b5183b24f4f2f2fc0150efd0ce4cbf3f60c5b89547ca79a5f9096fa0930e182'
def donor():
 p=Path(os.environ['ORANGE_WAVE10_Y47'])/'admission.py';require(hashlib.sha256(p.read_bytes()).hexdigest()==PIN,'exact Wave10 detached admission guard');name='_orange_pinned_y47_admission'
 if name not in sys.modules:
  spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
 return sys.modules[name]

def current_witness(g,core,bridge,src,p,selected,call,out,lease,decision):
 """Read exact current native source/fact/row/lease; no response or output ID."""
 try:
  if bridge.core is not core or bridge.active is not call or call.proposal is not p or call.selected is not selected or src.declaration.source_id!=call.source_id or p.qualification!='source_only'or p.slot_permit is not None or not src.validate_current(core,p)or src.resolve_selected(core,selected)is not p:return None
  if call.lease is not lease or call.decision is not decision or lease is None or decision is None or not decision.authority or decision.receipt is None or getattr(out,'language_onset',None)is not True or call.pos!=0 or tuple(call.prefix)!=():return None
  rr=decision.receipt;row,_,_=lease.resolve(bridge.ro,selected,rr)
  if row is None or row!=rr.row:return None
  q=bridge.declared[call.source_id];cue,ctx=bridge.query[call.source_id];status,f=bridge.fact_registry.qualify(bridge.query_registry,cue,ctx,q.operation)
  if status!='QUALIFIED'or f is None:return None
  try:
   if not bridge.fact_registry.current(f,bridge.query_registry,cue,ctx,q.operation):return None
   dg=hashlib.sha256(f'{rr.bank_sha256}:{rr.row}:{rr.selected_vec_sha256}'.encode()).hexdigest();return g.Witness(call.source_id,cue.revision,cue.raw_sha,f.evidence_digest,f.fact_epoch,row,rr.registry_epoch,dg,lease,True,True,True,True,True)
  finally:bridge.fact_registry.release(f)
 except (ValueError,RuntimeError,LookupError,AttributeError):return None

class SourceGain:
 def __init__(self,core,bridge,gain):require(bridge.core is core and type(gain)in(float,int)and gain in(0,.25,1),'fixed gain source owner');self.core=core;self.bridge=bridge;self.gain=float(gain);self.g=donor();self.receipts=[]
 @contextmanager
 def scope(self):
  core=self.core;loop=core.spiking_language_loop;bridge=self.bridge;g=self.g;require(loop.d_features==516 and len(loop.token_ids)==50257,'fixed actual native scorer');old_bind=SourceScope.bind_selected;old_decoder=SpikingLanguageLoop.decoder_input;old_predict=SpikingLanguageLoop.predict;old_learn=SpikingLanguageLoop.learn;selected=None;active=None;stamp=None;hop=-1
  def close():
   nonlocal stamp
   if stamp is not None and stamp.get('lease')is not None:stamp['lease'].close(core,stamp['call'])
   stamp=None
  def bind(src,owner,p,x):
   nonlocal selected
   result=old_bind(src,owner,p,x)
   if owner is core:selected=(src,p,x)
   return result
  def predict(owner,cortical_out,*args,**kw):
   nonlocal active,hop,stamp
   if owner is not loop:return old_predict(owner,cortical_out,*args,**kw)
   require(active is None,'nested source gain prediction');close();hop+=1;active=dict(kind='predict',out=cortical_out,count=0)
   try:return old_predict(owner,cortical_out,*args,**kw)
   except BaseException:close();raise
   finally:active=None
  def learn(owner,cortical_out,*args,**kw):
   nonlocal active
   if owner is not loop:return old_learn(owner,cortical_out,*args,**kw)
   require(active is None,'nested source gain learn');s=stamp
   if s is not None and s.get('lease')is not None:
    pending=_PREDICTIONS.get(loop);require(s['out']is cortical_out and pending is not None and pending[0]is cortical_out and not s.get('learned')and g.same(s['proof'],s['supplier']()),'source revoked or changed before actual native learn')
   active=dict(kind='learn',out=cortical_out,count=0)
   try:
    result=old_learn(owner,cortical_out,*args,**kw)
    if s is not None and s.get('lease')is not None:
     require(active['count']==(2 if result.get('updated')else active['count']),'actual native forward/transpose read count');s['learned']=True
    return result
   finally:active=None
  def decoder(owner,vector):
   nonlocal stamp
   base=old_decoder(owner,vector)
   if owner is not loop:return base
   call=bridge.active
   if active is not None and active['kind']=='predict':
    require(active['count']==0,'one actual full-vocab decoder prediction');active['count']+=1;out=active['out']
    if call is None or selected is None or not loop.last_spike_nonzero:return base
    src,p,x=selected;lease=call.lease;decision=call.decision;supplier=lambda:current_witness(g,core,bridge,src,p,x,call,out,lease,decision);proof=supplier()
    if not g.eligible(proof):self.receipts.append(dict(source=call.source_id,hop=hop,gain=1.,reason='unqualified_exact_base'));return base
    lease0=g.Lease(core,call,lease,supplier);lease0.__enter__()
    try:
     tok=lease0.issue(core,call,hop,'forward');y=lease0.transform(core,call,tok,hop,'forward',base,self.gain)
    except BaseException:lease0.close(core,call);raise
    stamp=dict(lease=lease0,call=call,supplier=supplier,proof=proof,out=out,base_sha=t_sha(base),value=y.detach().clone(),hop=hop,learned=False);self.receipts.append(dict(source=call.source_id,hop=hop,gain=self.gain,reason='current_observed_source_ONSET',base_sha=t_sha(base),out_sha=t_sha(y),row=proof.row_id));return y
   if active is not None and active['kind']=='learn':
    if stamp is None or stamp.get('lease')is None:return base
    require(stamp['out']is active['out']and call is stamp['call']and g.same(stamp['proof'],stamp['supplier']()),'revoked same-hop source before decoder/transpose');i=active['count'];active['count']+=1
    if i==0:require(t_sha(base)==stamp['base_sha'],'same actual scored feature read');return stamp['value'].to(base)
    require(i==1,'one actual native transpose per scored hop');tok=stamp['lease'].issue(core,call,stamp['hop'],'transpose');return stamp['lease'].transform(core,call,tok,stamp['hop'],'transpose',base,self.gain)
   # Existing read-only telemetry asks for last actual decoder feature again.
   if stamp is not None and call is stamp['call']and vector is loop.last_features and t_sha(base)==stamp['base_sha']:
    require(g.same(stamp['proof'],stamp['supplier']()),'revoked source telemetry');return stamp['value'].to(base)
   return base
  try:
   with patch.object(SourceScope,'bind_selected',bind),patch.object(SpikingLanguageLoop,'predict',predict),patch.object(SpikingLanguageLoop,'learn',learn),patch.object(SpikingLanguageLoop,'decoder_input',decoder):yield self
  finally:close()
