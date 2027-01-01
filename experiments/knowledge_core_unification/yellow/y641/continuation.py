"""New same-seed causal owner, locally exact native residual remap; no archived owner authority."""
import json,time
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y620.carrier import tree_rows,build_carrier
from experiments.knowledge_core_unification.yellow.y563.run import advance
from experiments.knowledge_core_unification.yellow.y563.audit import audit_segment
from experiments.knowledge_core_unification.yellow.y557.plan import start,propose,events
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance as custody_advance
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y593.run import scope_state
from experiments.knowledge_core_unification.yellow.y593.native import execute_current
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from experiments.knowledge_core_unification.yellow.y596.run import prior_exact,old_current_exact,rollback_preview
from experiments.knowledge_core_unification.yellow.y611.prior import proposal_panel,verify_binding
from experiments.knowledge_core_unification.yellow.y611.qualification import stock_stage,qualify,TICK_CAP,TOTAL_CAP
from experiments.knowledge_core_unification.yellow.y561.staged import Scope
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from experiments.knowledge_core_unification.yellow.y641.policy import seal,choose,original

PHASES=('shadow','stock_probe','active_preview','committed')
def cfg_capture(core):
 return [dict(zone=z,dt=float(c.pyr.cfg.dt),c_m=float(c.pyr.cfg.c_m),g_d=float(c.pyr.cfg.g_d),cfg_sha=data_sha256(asdict(c.pyr.cfg))) for z,c in enumerate(core.moe_cortex.columns)]
def eq(a,b):return digest(a)==digest(b)
def continue_route(core,q,m,trees,tr,p,s,cc,mp,l,x,trigger,wt,h0,alt,save,checkpoint):
 v0,seen0=validate(q,m,l);cnt=alt['counts'];alt['tonic_units']=0;save()
 while l.next_tick<=l.start_tick+l.max_ticks:
  v,seen=validate(q,m,l)
  if np.array_equal(seen,q.packet.h()>0):break
  cur=scope_state(core,q,m);need(cur['weight']==wt and q.validate(m).payload==h0 and cur['clock']==[l.next_tick-1]*2 and getattr(core,'external_sleep_phase_fn',None) is None,'same current immutable h/weights/clock');safe=safety(chemistry(core));
  if not any(safe):break
  bound=suffix(q,m,l,trees,p,s,cc,mp);panel=proposal_panel(q,m,l,trees,safe);nom=seal(panel,cur);first=l.next_tick==trigger['current']['clock'][0]+1;
  if first:need(eq(cur,trigger['current']) and eq(panel,trigger['nominal_panel']) and eq(nom,trigger['nomination']),'same actual presealed trigger before richer current observation')
  row=dict(tick=l.next_tick,current=cur,safe=list(safe),prefix_ledger_seal=l.seal,old_plan_sha=p.identity,bound=bound,panel=panel,nomination=nom,live_config=cfg_capture(core),tonic_before=alt['tonic_units'],status='prior_nomination_sealed');alt['records'].append(row);save();shadow=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(),'correct'),cur,'shadow',cnt,checkpoint);route=tuple(shadow['raw']['receipt']['frame']['active']);ev=events(shadow['raw']['receipt']['frame'],l.next_tick,4,2);row.update(shadow=shadow,route=list(route),stock_event=list(ev));save()
  if first:
   need(old_current_exact(shadow['raw'],trigger['shadow']['raw']),'same actual current stock shadow from own causal trigger');oz=trigger['original_zone'];n0=original(nom,oz);need(n0 is not None and oz in route,'original prior nominal candidate in exact actual route');stock0=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(oz,),'correct'),cur,'stock_probe',cnt,checkpoint,probe_stock=True);need(old_current_exact(stock0['raw'],trigger['candidates'][0]['raw']),'same exact original stock action current refusal');st0=stock_stage(n0,stock0,cur,p,s,cc,tr,safe,route,alt['tonic_units']);row['original']=dict(nomination=n0,stock=stock0,stage=st0,original_tonic_not_tested=True);save();need(stock0['raw']['receipt']['reason'][oz]=='missing_current_event' and st0['branch']['all_exact'],'original exact inverse event-only refusal');save()
  child=choose(nom,list(route),list(ev),first,trigger['original_zone']);row['selected_nominee']=child;candidate=shadow;chosen=(p,s,cc,mp,bound);pr=None;sub=();row['status']='current_no_candidate' if child is None else 'current_candidate_processing';save()
  if child is not None:
   z=child['selected']['zone'];
   if first:need(z!=trigger['original_zone'],'actual presealed alternate differs from original')
   try:built,pp,ps,bnd=verify_binding(q,m,l,trees,safe,route,cur,panel,child)
   except ValueError as ex:
    if str(ex) not in ('actual route complete exact region required','identical before-route structural candidate under actual route, no substitution'):raise
    row['binding_refusal']=str(ex)
   else:
    codes,mapping=built['codecs'],built['mapping'];row.update(alternate_plan=asdict(pp),alternate_mapping=mapping,alternate_suffix=bnd,built_sha=built['sha']);dc=propose(pp,ps,safe,(z,),'correct');stock=rollback_preview(core,q,m,pp,ps,codes,x,dc,cur,'stock_probe',cnt,checkpoint,probe_stock=True);st=stock_stage(child,stock,cur,pp,ps,codes,tr,safe,route,alt['tonic_units']);row.update(stock_probe=stock,stage=st);save();active=None
    if st['admitted_to_exact_preview'] and st['local_minimum_units']>0:active=rollback_preview(core,q,m,pp,ps,codes,x,dc,cur,'active_preview',cnt,checkpoint,st['prepared']);row['active_preview']=active;save()
    cand,pf=qualify(child,stock,st,active,cur,pp,ps,codes,tr,safe,route,alt['tonic_units']);row['proof']=pf;save()
    if pf['qualified']:candidate=cand;chosen=(pp,ps,codes,mapping,bnd);pr=st['prepared'] if pf['execution_kind']=='joint' else None;sub=(z,)
  pp,ps,codes,mapping,bnd=chosen;need(eq(scope_state(core,q,m),cur),'unchanged full same-current root before separately actual selected commit');require_quiescent_prediction_credit(core.spiking_language_loop,'Y629 actual selected current commit');dc=propose(pp,ps,safe,sub,'correct');sc=Scope(**candidate['scope']);_,actual=execute_current(core,q,m,codes,pp,ps,x,dc,sc,'committed',cnt,checkpoint,pr,bool(sub and pr is None),cur['resource']);row.update(actual=actual,actual_scope=dict(owner_sha=sc.owner_sha,root_sha=sc.root_sha,tick=sc.tick,action_sha=sc.action_sha),selected_subset=list(sub),selected_preview_sha=candidate['sha']);save();need(digest(actual)==candidate['sha'],'separate actual current selected native raw parity');units=actual['actual_tonic_units'];need(type(units) is int and 0<=units<=TICK_CAP and alt['tonic_units']+units<=TOTAL_CAP and (bool(sub) or units==0),'strict actual cumulative tonic');after,ns,cust=custody_advance(q,m,l,trees,pp,ps,codes,mapping,actual['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd)
  if sub:need(cust['full_requested'] and cust['actual_added_count']==panel['requested_coordinates'] and cust['actual_added_sha']==panel['requested_facts_sha'] and F(*cust['actual_spent'])*2**22==child['selected']['current_mass_units'],'one original pending whole factual facet only')
  else:need(cust['actual_added_count']==0 and F(*cust['actual_spent'])==0,'actual no-drive adds zero factual/dose')
  alt['tonic_units']+=units;row.update(custody=cust,post_ledger=asdict(after),post_state=asdict(ns),status='actual_selected_and_custody_exact');l,p,s,cc,mp=after,pp,ns,codes,mapping;save()
 v,seen=validate(q,m,l);need(v[seen0].tobytes()==v0[seen0].tobytes() and np.all(seen[seen0]) and learned(core)==wt and q.validate(m).payload==h0,'same exact old measured bytes/h/weights');ok=bool(np.array_equal(seen,q.packet.h()>0) and np.max(abs(v-q.packet.h()))<=1e-4);alt.update(status='qualified_complete_field' if ok else 'absolute_horizon_refusal',observed=int(seen.sum()),required=int((q.packet.h()>0).sum()),max_error=float(np.max(abs(v-q.packet.h()))),final_ledger=asdict(l),old_prefix_bitwise=True,final_scope=scope_state(core,q,m));save()
 return alt['status']
