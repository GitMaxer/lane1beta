"""Locked Y606 predictor, same-source whole-facet nominal offers, one
pre-shadow nomination. Updates from actual same-current stock shadow ONLY
AFTER actual committed native tick; shadow counterfactual is distinguished.
No physical authority, no treated-target event feedback, no future label.
"""
from fractions import Fraction as F
from hashlib import sha256
from copy import deepcopy
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import validate
from experiments.knowledge_core_unification.yellow.y557.plan import events,start,propose
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp,search,make_signature,key
from experiments.knowledge_core_unification.yellow.y600.custody import suffix
from experiments.knowledge_core_unification.yellow.y602.bind import proposals,bind_actual
from experiments.knowledge_core_unification.yellow.y606.event_rank import Predictor,choose_event,prediction_material
from experiments.knowledge_core_unification.yellow.y601.rank import rank
MODES=('event_marginal','gibbs_route')

def array_pin(a):
 a=np.ascontiguousarray(a);need(np.isfinite(a).all(),'actual finite model state');return [list(a.shape),a.dtype.str,sha256(a.tobytes()).hexdigest()]
def model_pin(p):return digest([array_pin(p.route.w),array_pin(p.markov.counts),array_pin(p.rh.ema),p.rh.last,array_pin(p.eh.ema),array_pin(p.eh.last),array_pin(p.ew)])

def proposal_panel(q,m,l,trees,safe):
 """Existing Y602 exact one lowest pending whole facet nominal proposals;
 independently account every safe-zone search, never silently hide unknown.
 Pre-current safe chemistry/gains only, no current actual top2/event label.
 """
 _,seen=validate(q,m,l);packet=q.validate(m);h=packet.h();pending=(h>0)&~seen;ids=np.flatnonzero(pending.any(1));need(len(ids)>0 and type(safe) is tuple and len(safe)==4 and all(type(z) is bool for z in safe),'nonempty original pending whole source obligation and actual current chemistry')
 req=(int(ids[0]),);entries=tuple(valid(t) for t in trees);rows=[];out=[]
 for z in range(4):
  status='unsafe_current_chemistry' if not safe[z] else 'insufficient_actual_branch_capacity' if len(entries[z])<max(3,int(pending[req[0]].sum())) else None
  if status:rows.append(dict(zone=z,status=status));continue
  cur=tuple(req if i==z else () for i in range(4));sig=make_signature(h,pending,cur,entries,l.scale)
  if sig is None:rows.append(dict(zone=z,status='nominal_representation_refusal'));continue
  r=search(h,seen,entries,safe,(z,),l.scale,unpair(l.budget)-unpair(l.spent),l.start_tick+l.max_ticks-l.next_tick+1,req,sig,explicit=True)
  if not r['complete']:rows.append(dict(zone=z,status='bounded_unknown',search_sha=r['sha'],reason=r['reason']));continue
  reg=[x for x in r['region'] if x['current_signature']==sig]
  if not reg or not reg[0]['feasible_frontier']:rows.append(dict(zone=z,status='no_exact_global_nominal_feasibility',search_sha=r['sha']));continue
  best=min(reg[0]['feasible_frontier'],key=key);out.append(dict(zone=z,requested=req,signature=sig,current_mass_units=best['current_mass_units'],full_mass_units=best['mass_units'],lower_ticks=best['forced_lower_ticks'],candidate_sha=best['sha'],search_sha=r['sha'],physical_authority=False));rows.append(dict(zone=z,status='nominal_exact_feasible',search_sha=r['sha']))
 need(digest(out)==digest(proposals(q,m,l,trees,safe)),'exact prior Y602 nominal offers independently replayed');unknown=any(r['status']=='bounded_unknown' for r in rows)
 return stamp(dict(status='bounded_search_unknown_no_nomination' if unknown else 'complete_nominal_proposal_panel',source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,tick=l.next_tick,safe=list(safe),requested=list(req),requested_coordinates=int(pending[req[0]].sum()),requested_facts_sha=digest([(req[0],int(j)) for j in np.flatnonzero(pending[req[0]])]),remaining_budget=list((unpair(l.budget)-unpair(l.spent)).as_integer_ratio()),remaining_ticks=l.start_tick+l.max_ticks-l.next_tick+1,zone_outcomes=rows,candidates=out,physical_authority=False))

def verify_binding(q,m,l,trees,safe,route,cur,panel,nomination):
 body(panel);body(nomination);need(digest(proposal_panel(q,m,l,trees,safe))==digest(panel) and nomination['panel_sha']==panel['sha'] and nomination['owner_sha']==cur['owner_sha'] and nomination['root_sha']==cur['root_sha'] and nomination['tick']==l.next_tick and nomination['selected'] is not None,'exact pre-shadow sealed nominal proposal/current actual root')
 proposal=nomination['selected'];z=proposal['zone'];need(z in route and safe[z],'actual observed current route coverage before binding, no fallback nomination')
 b=bind_actual(q,m,l,trees,safe,route,cur['owner_sha'],cur['root_sha'],proposal);p=b['plan'];s=start(p,l.next_tick-1);bound=suffix(q,m,l,trees,p,s,b['codecs'],b['mapping']);need(unpair(bound['remaining_nominal'])*2**22==proposal['full_mass_units'] and list(proposal['requested'])==panel['requested'] and tuple(b['subset'])==(z,) and any(digest(c)==digest(proposal) for c in panel['candidates']),'identical prior nominal proposal and full current suffix')
 return b,p,s,bound

class ModelTape:
 """One chronology per actual arm. Source-free priming then nominations.
 No call to model.advance before actual tick commit and verified shadow label.
 """
 def __init__(self,rw,rb,ew,last_tick):
  self.p=Predictor(rw,rb,ew);need(type(last_tick) is int and last_tick>=0,'actual preceding clock');self.last_tick=last_tick;self.pending=None
 def clone(self):need(self.pending is None,'no unresolved nomination');return deepcopy(self)
 def pin(self):return digest([model_pin(self.p),self.last_tick])
 def prepare_history(self,pre):
  need(self.pending is None and pre['tick']==self.last_tick,'actual contiguous source-free history pre-current clock');old=self.pin();pr=self.p.predict(pre);need(self.pin()==old,'pure locked prediction');r=stamp(dict(kind='source_free_history_prediction_before_actual_tick',pre_tick=pre['tick'],tick=self.last_tick+1,pre_resource_sha=pre['sha'],prediction_sha=digest(prediction_material(pr)),model_before_sha=old,physical_authority=False));self.pending=(r,pr);return r
 def commit_history(self,sealed,actual_frame):
  body(sealed);need(self.pending is not None and digest(self.pending[0])==digest(sealed) and sealed['kind']=='source_free_history_prediction_before_actual_tick' and self.pin()==sealed['model_before_sha'] and actual_frame['tick']==sealed['tick']==self.last_tick+1,'only separately executed exact chronologically contiguous actual stock history label');pr=self.pending[1];old=self.pin();ev=events(actual_frame,actual_frame['tick'],4,2);self.p.advance(pr,actual_frame['active'],ev);self.last_tick=actual_frame['tick'];self.pending=None;return stamp(dict(kind='actual_committed_source_free_history',history_pre_sha=sealed['sha'],pre_tick=sealed['pre_tick'],tick=self.last_tick,prediction_sha=sealed['prediction_sha'],model_before_sha=old,model_after_sha=self.pin(),active=list(actual_frame['active']),event=list(ev),physical_authority=False))
 def prime(self,pre,actual_frame):
  # Retrospective dry replay only; native caller explicitly prepares before
  # its actual physical history tick and commits afterwards.
  return self.commit_history(self.prepare_history(pre),actual_frame)
 def nominate(self,pre,panel,cur,mode):
  body(panel);need(self.pending is None and mode in MODES and pre['tick']==self.last_tick and panel['tick']==self.last_tick+1 and cur['clock']==[self.last_tick,self.last_tick] and cur['resource']['sha']==pre['sha'],'same current actual pre-state, no previous unresolved nomination')
  old=self.pin();pr=self.p.predict(pre);need(self.pin()==old,'locked model prediction does not update');safe=tuple(panel['safe']);cs=panel['candidates'];selected=None
  if panel['status']=='complete_nominal_proposal_panel':selected=choose_event(pr['event_marginal'],cs,safe) if mode=='event_marginal' else rank(pr['route'],cs,safe)
  r=stamp(dict(status='sealed_pre_shadow_nomination' if selected else 'sealed_pre_shadow_no_nomination',mode=mode,owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=panel['tick'],pre_resource_sha=pre['sha'],panel_sha=panel['sha'],model_before_sha=old,prediction_material=prediction_material(pr),prediction_sha=digest(prediction_material(pr)),selected=selected,physical_authority=False,actual_commit_required=True));self.pending=(r,pr);return r
 def advance_after_commit(self,nom,shadow,actual,selected_preview_sha,kind):
  """Actual stock-shadow observation only; treated native actual event
  never trains stock propensity. Exact commit raw parity and chronology are
  necessary external native receipts, including no-drive exact shadow commit.
  """
  body(nom);need(self.pending is not None and digest(self.pending[0])==digest(nom) and self.pin()==nom['model_before_sha'] and kind in ('committed_stock_no_drive','committed_source_bound_candidate'),'sealed current prior, independent actual commit before update');pr=self.pending[1];r=shadow['raw'];s=shadow['scope'];sc=actual['resource']['scope'];need(shadow['sha']==digest(r) and shadow['physical_authority'] is False and digest(actual)==selected_preview_sha and s['owner_sha']==sc['owner_sha']==nom['owner_sha'] and s['root_sha']==sc['root_sha']==nom['root_sha'] and s['tick']==sc['tick']==nom['tick']==self.last_tick+1 and not r['receipt']['decision']['subset'] and r['actual_tonic_units']==0 and not any(r['receipt']['qualified']) and all(v is None or F(*v['mass'])==0 for v in r['receipt']['deliveries']),'actual same-root stock shadow and separately committed current receipt')
  if kind=='committed_stock_no_drive':need(digest(actual)==shadow['sha'] and selected_preview_sha==shadow['sha'] and not actual['receipt']['decision']['subset'],'actual committed stock shadow parity exactly, no candidate source')
  else:need(nom['selected'] is not None and tuple(actual['receipt']['decision']['subset'])==(nom['selected']['zone'],) and actual['receipt']['qualified'][nom['selected']['zone']],'actual nominated source qualified before any model update')
  f=r['receipt']['frame'];ev=events(f,f['tick'],4,2);actualf=actual['receipt']['frame'];treat=events(actualf,actualf['tick'],4,2);old=self.pin();self.p.advance(pr,f['active'],ev);self.last_tick=nom['tick'];self.pending=None
  return stamp(dict(kind='actual_committed_stock_shadow_label' if kind=='committed_stock_no_drive' else 'actual_counterfactual_stock_shadow_label_after_source_commit',nomination_sha=nom['sha'],tick=self.last_tick,model_before_sha=old,model_after_sha=self.pin(),actual_shadow_sha=shadow['sha'],actual_committed_raw_sha=digest(actual),stock_active=list(f['active']),stock_event=list(ev),committed_treated_active=list(actualf['active']),committed_treated_event=list(treat),treated_events_used_for_training=False,physical_authority=False))
