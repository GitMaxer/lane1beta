"""Repeated Y620 owner, fixed actual prefix, independent residual event remap."""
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
from experiments.knowledge_core_unification.yellow.y629.policy import seal,choose,original

PREFIX=45;TICK=86;SEED=28693;PHASES=('shadow','stock_probe','active_preview','committed')
def eq(a,b):return digest(a)==digest(b)
def counts():return dict(committed=0,preview=0)
def cfg_capture(core):
 return [dict(zone=z,dt=float(c.pyr.cfg.dt),c_m=float(c.pyr.cfg.c_m),g_d=float(c.pyr.cfg.g_d),cfg_sha=data_sha256(asdict(c.pyr.cfg))) for z,c in enumerate(core.moe_cortex.columns)]
def row_priors(a,b):
 need(len(a)==len(b),'actual same fixed prefix attempted length');return [prior_exact(x,y) for x,y in zip(a,b,strict=True)]
def study(core,lex,session,bridge,A,B,D,fits,result,save,seed,out,prior_path):
 raw=prior_path.read_bytes();archive=json.loads(raw);m=session['memory'];need(seed==SEED==archive['seed'] and archive['status']=='robust_or_physical_refused' and archive['robust_refused']=='one_or_more_source_physical_support_refused' and result['base_D_sha']==archive['base_D_sha']==data_sha256(D),'exact fixed repeated actual D and prior physical refusal');need(result['B_bridge_sha']==archive['B_bridge_sha'] and eq(result['same_support'],archive['same_support']),'same actual typed source/chart bridge');need(result['fresh_no_held_before_seal'] and not result.get('held'),'no held native speech in this diagnostic');rest=state_hash(core);rp=rng_pin();t=clocks(core);wt=learned(core);result['diag']=dict(archive_raw_sha=sha256(raw).hexdigest(),rest_owner_sha=rest,rest_rng=rp,rest_clock=t,weight=wt,prefix_ticks=PREFIX,target_tick=TICK,horizon=64,tonic_caps=[TICK_CAP,TOTAL_CAP],sources=[]);d=result['diag'];save();all_complete=True
 def cp(label,phase,receipt):
  with out.with_suffix('.diag_journal.jsonl').open('a') as f:f.write(json.dumps(dict(source=label,scope=phase,row=receipt),separators=(',',':'),allow_nan=False)+'\n')
  save()
 for a0 in archive['sources_fit']:
  label=a0['source'];q=QualifiedPacket.issue(m,key(label));h0=q.validate(m).payload;ar=a0['attempts']['preview_stock']['physical'];need(q.packet.source_pin==ar['source_pin'] and q.packet.h_sha==ar['h_sha'],'same archive and current h/source');rec=dict(source=label,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,control=dict(counts=counts(),status='pending'),alternate=dict(prefix_counts=counts(),counts={k:0 for k in PHASES},records=[],status='pending'));d['sources'].append(rec);save();base=rec['control'];alt=rec['alternate'];trees=tuple(c.dendrite for c in core.moe_cortex.columns);tr=tree_rows(core);need(eq(tr,ar['trees']),'exact actual trained tree bytes vs archived source');rec['trees']=tr
  with core.evaluation_context():
   g,cc,p=build_carrier(core,q,m);need(eq(asdict(g),ar['geometry']) and eq(asdict(p),ar['plan']),'same initial exact geometry and original nominal represented budget');rec.update(geometry=asdict(g),plan=asdict(p),initial_scope=scope_state(core,q,m));l0=begin(q,m,clocks(core)[0],p.budget,p.scale);s0=start(p,l0.start_tick);base['initial_scope']=scope_state(core,q,m);save();ss,seg=advance(core,q,m,cc,p,s0,'correct',base['counts'],lambda z:cp(label,'control',z),64);seg=json.loads(json.dumps(seg));base['segment']=seg;_,au=audit_segment(dict(trees=tr,weight=wt),cc,p,'correct',seg,s0);base['audit']=au;ll=append_epoch(q,m,l0,g,p,[x['receipt'] for x in seg['records']]);v,seen=validate(q,m,ll);base.update(ledger=asdict(ll),observed=int(seen.sum()),required=int((q.packet.h()>0).sum()),max_error=float(np.max(abs(v-q.packet.h()))),status='actual_original_horizon_refusal' if not np.array_equal(seen,q.packet.h()>0) else 'actual_original_complete');save()
   try:
    pri=row_priors(seg['records'],ar['segment']['records']);base['archival_all_physical_exact']=True;base['archival_full_owner_exact_rows']=sum(x['archive_full_owner_exact'] for x in pri);base['archival_target_full_owner_exact']=pri[PREFIX]['archive_full_owner_exact'];base['archival_target_scope']={k:ar['segment']['records'][PREFIX][k] for k in ('pre_sha','pre_rng','snapshot_sha','pre_chemistry')};base['current_target_scope']={k:seg['records'][PREFIX][k] for k in ('pre_sha','pre_rng','snapshot_sha','pre_chemistry')};need(base['archival_target_full_owner_exact'],'unexplained archive full-owner timestamp/metadata gap: no archive full runtime to independently classify');need(base['status']=='actual_original_horizon_refusal' and base['observed']==12 and len(seg['records'])==64,'same original actual full attempt refusal');need(len(seg['records'][PREFIX]['candidates'])==1 and seg['records'][PREFIX]['candidates'][0]['subset']==[0] and seg['records'][PREFIX]['candidates'][0]['raw']['receipt']['reason'][0]=='missing_current_event','same actual control original event-only refusal');base['archival_target_refusal_exact']=True
   except ValueError as ex:base['archive_reproduction_refusal']=str(ex);alt['status']='archive_exact_reproduction_refusal';all_complete=False;save()
  need(state_hash(core)==rest and rng_pin()==rp and clocks(core)==t and learned(core)==wt,'ordinary full source control rollback');base['owner_rollback_exact']=True;save()
  if alt['status']=='archive_exact_reproduction_refusal':continue
  with core.evaluation_context():
   need(eq(scope_state(core,q,m),base['initial_scope']),'same actual full owner pre baseline/alternate');g,cc,p=build_carrier(core,q,m);l0=begin(q,m,clocks(core)[0],p.budget,p.scale);s0=start(p,l0.start_tick);stim=[];orig=core.compute_stimulus_vec64
   def cap(ids):z=orig(ids);stim.append(z.detach().clone());return z
   with scoped(core,'compute_stimulus_vec64',cap):s,seg=advance(core,q,m,cc,p,s0,'correct',alt['prefix_counts'],lambda z:cp(label,'alternate_prefix',z),PREFIX)
   seg=json.loads(json.dumps(seg));alt['prefix']=seg;save();need(len(stim)==1 and len(seg['records'])==PREFIX and eq(seg['records'],base['segment']['records'][:PREFIX]),'exact same-run current physical full 45-row prefix');x=stim[0];alt['stimulus']=packed(x);l=append_epoch(q,m,l0,g,p,[r['receipt'] for r in seg['records']]);v0,seen0=validate(q,m,l);need(int(seen0.sum())==12 and l.next_tick==TICK and l.start_tick+l.max_ticks-l.next_tick+1==19,'same 12 old original factual coords, absolute remaining19');alt['prefix_ledger']=asdict(l);cur=scope_state(core,q,m);a=base['segment']['records'][PREFIX];need(cur['owner_sha']==a['pre_sha'] and cur['root_sha']==a['snapshot_sha'] and cur['rng']==a['pre_rng'] and eq(chemistry(core),a['pre_chemistry']) and cur['clock']==[TICK-1]*2 and cur['weight']==wt,'same full current repeated root as actual original refusal control');alt['target_scope']=cur;alt['status']='running';alt['tonic_units']=0;mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);save();cnt=alt['counts']
   def checkpoint(z):cp(label,'alternate_current',z)
   while l.next_tick<=l.start_tick+l.max_ticks:
    v,seen=validate(q,m,l)
    if np.array_equal(seen,q.packet.h()>0):break
    cur=scope_state(core,q,m);need(cur['weight']==wt and q.validate(m).payload==h0 and cur['clock']==[l.next_tick-1]*2 and getattr(core,'external_sleep_phase_fn',None) is None,'same current immutable h/weights/clock');safe=safety(chemistry(core));need(any(safe),'current source safety refused');bound=suffix(q,m,l,trees,p,s,cc,mp);panel=proposal_panel(q,m,l,trees,safe);nom=seal(panel,cur);first=l.next_tick==TICK;row=dict(tick=l.next_tick,current=cur,safe=list(safe),prefix_ledger_seal=l.seal,old_plan_sha=p.identity,bound=bound,panel=panel,nomination=nom,live_config=cfg_capture(core),tonic_before=alt['tonic_units'],status='prior_nomination_sealed');alt['records'].append(row);save();shadow=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(),'correct'),cur,'shadow',cnt,checkpoint);route=tuple(shadow['raw']['receipt']['frame']['active']);ev=events(shadow['raw']['receipt']['frame'],l.next_tick,4,2);row.update(shadow=shadow,route=list(route),stock_event=list(ev));save()
    if first:
     need(old_current_exact(shadow['raw'],a['shadow']['raw']),'same actual current stock shadow from original control');n0=original(nom);need(n0 is not None and 0 in route,'original prior nominal candidate in exact actual route');stock0=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(0,),'correct'),cur,'stock_probe',cnt,checkpoint,probe_stock=True);need(old_current_exact(stock0['raw'],a['candidates'][0]['raw']),'same exact original stock action current refusal');st0=stock_stage(n0,stock0,cur,p,s,cc,tr,safe,route,alt['tonic_units']);row['original']=dict(nomination=n0,stock=stock0,stage=st0);save();need(stock0['raw']['receipt']['reason'][0]=='missing_current_event' and st0['branch']['all_exact'],'original exact inverse event-only refusal');need(not st0['admitted_to_exact_preview'],'original current comparator unexpectedly feasible; remap seam diagnostic refuses');_,proof0=qualify(n0,stock0,st0,None,cur,p,s,cc,tr,safe,route,alt['tonic_units']);row['original']['proof']=proof0;save()
    child=choose(nom,list(route),list(ev),first);row['selected_nominee']=child;candidate=shadow;chosen=(p,s,cc,mp,bound);pr=None;sub=();row['status']='current_no_candidate' if child is None else 'current_candidate_processing';save()
    if child is not None:
     z=child['selected']['zone'];
     if first:need(z==3,'actual presealed current original-alternate zone3 root match')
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
    if sub:need(cust['full_requested'] and cust['actual_added_count']==panel['requested_coordinates']==4 and cust['actual_added_sha']==panel['requested_facts_sha'] and F(*cust['actual_spent'])*2**22==child['selected']['current_mass_units'],'one original pending whole factual facet only')
    else:need(cust['actual_added_count']==0 and F(*cust['actual_spent'])==0,'actual no-drive adds zero factual/dose')
    alt['tonic_units']+=units;row.update(custody=cust,post_ledger=asdict(after),post_state=asdict(ns),status='actual_selected_and_custody_exact');l,p,s,cc,mp=after,pp,ns,codes,mapping;save()
   v,seen=validate(q,m,l);need(v[seen0].tobytes()==v0[seen0].tobytes() and np.all(seen[seen0]) and learned(core)==wt and q.validate(m).payload==h0,'same exact old12 measured bytes/h/weights');ok=bool(np.array_equal(seen,q.packet.h()>0) and np.max(abs(v-q.packet.h()))<=1e-4);alt.update(status='qualified_complete_field' if ok else 'absolute_horizon_refusal',observed=int(seen.sum()),required=int((q.packet.h()>0).sum()),max_error=float(np.max(abs(v-q.packet.h()))),final_ledger=asdict(l),old_prefix_bitwise=True,final_scope=scope_state(core,q,m));save();all_complete=all_complete and ok
  need(state_hash(core)==rest and rng_pin()==rp and clocks(core)==t and learned(core)==wt,'ordinary full alternate rollback');alt['owner_rollback_exact']=True;save()
 return all_complete
