"""Full field 24-tick Y476 with explicit support-mask-only control, same exact dose."""
from contextlib import contextmanager
from functools import wraps
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y458.chart import transmit
from experiments.knowledge_core_unification.yellow.y476.carrier import collect,ORDERS
from experiments.knowledge_core_unification.yellow.y470.carrier import context_delta

def mask_transmit(bridge,stock,rec,chart,lex,m,q,pin,ref):
 # First perform strict full measured receipt check, independent of mask.
 _,measured=bridge.transmit(stock,rec,chart,lex,m,q,pin,ref)
 F,P,Q=bridge.matrices();packet=q.validate(m);mask=(packet.h().ravel()>0).astype(float);coef=P@mask;d=Q@coef;ctx,cn,delta=bridge.context(stock,ref);n=float(np.linalg.norm(d))
 if n<=1e-8 or not np.isfinite(d).all():raise ValueError('degenerate mask direction')
 y=np.sqrt(.5)*ctx+np.sqrt(.5)*d/n;out=torch.from_numpy(y.copy()).to(stock);pin.verify(q,m)
 return out,dict(control='mask_only',bridge_sha=bridge.sha,chart_sha=chart.map_sha,coefficient=coef.tolist(),mask_positive=int(mask.sum()),field_error=rec.max_error,native_sha=rec.native_sha,source_pin=rec.source_pin,context_delta=delta,actual_chart_coords=(Q.T@out.detach().cpu().double().numpy()).tolist())

@contextmanager
def enter(core,q,m,codecs,mapping,bridge,chart,lex,mode,original_reference,carrier_log,transport_log,*,prepared=None,matched_reference=None):
 C=type(core);generate=C.pure_neural_generate_response;poles=C.compute_clause_attractor_poles;pin=PacketPin.capture(q,m)
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is not core:return generate(self,*a,**kw)
  internal='event' if mode in ('measured','mask_only') else mode
  rec,exact=collect(core,q,m,codecs,carrier_log,order=ORDERS[0],mapping=mapping,prepared=prepared,mode=internal)
  @wraps(poles)
  def pw(self,prompt,*args,**kwargs):
   p=poles(self,prompt,*args,**kwargs)
   if self is not core:return p
   if len(p)!=1:transport_log.append(dict(status='refused_multipole'));return p
   stock=p[0];y=stock;meta=None;reason=None;delta=context_delta(bridge,stock,original_reference);pin.verify(q,m)
   if mode in ('extra_lexical','carrier_lexical'):y,meta=transmit(core,lex,chart,m,prompt,stock)
   elif mode in ('measured','mask_only','neutral') and rec is not None and rec.status=='qualified_observation' and exact and matched_reference is not None:
    try:
     if mode=='mask_only':y,meta=mask_transmit(bridge,stock,rec,chart,lex,m,q,pin,matched_reference)
     else:y,meta=bridge.transmit(stock,rec,chart,lex,m,q,pin,matched_reference,neutral=mode=='neutral')
    except ValueError as ex:reason=str(ex)
   elif mode=='sham':reason='sham_no_factual_transport'
   else:reason='incomplete_current_event_receipt_or_unmatched_dose_or_reference'
   transport_log.append(dict(mode=mode,prompt=prompt,stock_pole=packed(stock),actual_pole=packed(y),original_context_delta=delta,native_poles=list(core.last_selected_ca3_pole_indices),meta=meta,reason=reason));return [y]
  with scoped(C,'compute_clause_attractor_poles',pw):return generate(self,*a,**kw)
 with scoped(C,'pure_neural_generate_response',gw):yield
