"""Exact repeated original Y611 current route replay, no selection changes.
Cross-process owner/derived receipt stamps separately normalized; all actual
native tensors/physical root/frame/resource/base retained. Same-run exact
full owner rollback and actual selected raw parity mandatory.
"""
from fractions import Fraction as F
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import validate
from experiments.knowledge_core_unification.yellow.y557.plan import propose,events
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety
from experiments.knowledge_core_unification.yellow.y558.audit import eq
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y561.staged import Scope
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y593.native import execute_current
from experiments.knowledge_core_unification.yellow.y593.run import scope_state
from experiments.knowledge_core_unification.yellow.y593.compare import physical_projection
from experiments.knowledge_core_unification.yellow.y596.run import rollback_preview
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from experiments.knowledge_core_unification.yellow.y611.prior import proposal_panel,verify_binding
from experiments.knowledge_core_unification.yellow.y611.qualification import stock_stage,qualify,TICK_CAP,TOTAL_CAP

def same_external_scope(a,b):return eq({k:v for k,v in a.items() if k!='owner_sha'},{k:v for k,v in b.items() if k!='owner_sha'})
def same_archive_raw(a,b):need(eq(physical_projection(a),physical_projection(b)),'actual archived raw physical tensors, native frame/base/branch/resources/action differ');return True

def same_physical_ledger(a,b):
 keys=('source_pin','h_sha','start_tick','next_tick','budget','spent','max_ticks','scale','measured','seen','physical_authority');return all(eq(a[k],b[k]) for k in keys)

def probe_original(core,q,m,h0,l,p,s,cc,mp,trees,trees_raw,x,cur,tape,tonic,arow,cnt,checkpoint,row):
 need(same_external_scope(cur,arow['current']) and cur['clock']==[l.next_tick-1]*2 and q.validate(m).payload==h0 and tape.pin()==arow['nomination']['model_before_sha'] and tonic==arow['spent_tonic_before'],'exact archived native current public root/RNG/clock/resources and pre-shadow predictor/tonic state');safe=safety(chemistry(core));need(list(safe)==arow['safe'],'actual archived current chemistry safe mask')
 bound=suffix(q,m,l,trees,p,s,cc,mp);panel=proposal_panel(q,m,l,trees,safe);nom=tape.nominate(cur['resource'],panel,cur,'event_marginal');need(eq(panel['candidates'],arow['panel']['candidates']) and eq(panel['requested'],arow['panel']['requested']) and eq(panel['zone_outcomes'],arow['panel']['zone_outcomes']) and nom['prediction_sha']==arow['nomination']['prediction_sha'] and eq(nom['selected'],arow['nomination']['selected']),'exact archived prior current candidate set/prediction/nominee before shadow')
 row.update(current=cur,safe=list(safe),pre_suffix=bound,panel=panel,nomination=nom,spent_tonic_before=tonic);prop=nom['selected'];sh=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(),'correct'),cur,'shadow',cnt,checkpoint);route=tuple(sh['raw']['receipt']['frame']['active']);need(route==tuple(arow['route']) and same_archive_raw(sh['raw'],arow['shadow']['raw']),'actual archived current stock shadow exact');row.update(shadow=sh,route=list(route));selected=sh;choice=(p,s,cc,mp,bound);pr=None;kind='committed_stock_no_drive';reason=panel['status'] if prop is None and panel['status']!='complete_nominal_proposal_panel' else 'no_exact_nominal_proposal' if prop is None else 'route_unavailable';bound_candidate=None
 if prop is not None and prop['zone'] in route:
  z=prop['zone'];b,pp,st,bnd=verify_binding(q,m,l,trees,safe,route,cur,panel,nom);codes,mapping=b['codecs'],b['mapping'];need(eq(asdict(pp),arow['bound_plan']) and eq(mapping,arow['bound_mapping']),'actual archived same current original nominee-bound plan/map');row.update(bound_plan=asdict(pp),bound_mapping=mapping,bound_suffix=bnd,built_sha=b['sha']);decision=propose(pp,st,safe,(z,),'correct');stock=rollback_preview(core,q,m,pp,st,codes,x,decision,cur,'stock_probe',cnt,checkpoint,probe_stock=True);need(same_archive_raw(stock['raw'],arow['stock_probe']['raw']),'actual archived original nominee stock branch probe/base/receipt');row['stock_probe']=stock;stage=stock_stage(nom,stock,cur,pp,st,codes,trees_raw,safe,route,tonic);need(stage['status']==arow['conditional_stage']['status'] and stage['local_minimum_units']==arow['conditional_stage']['local_minimum_units'] and eq(stage['branch'],arow['conditional_stage']['branch']),'actual archived original stock local/branch numeric stage status');row['conditional_stage']=stage;active=None
  if stage['admitted_to_exact_preview'] and stage['local_minimum_units']>0:active=rollback_preview(core,q,m,pp,st,codes,x,decision,cur,'active_preview',cnt,checkpoint,stage['prepared']);need(same_archive_raw(active['raw'],arow['active_preview']['raw']),'actual archived prior active tonic candidate physical receipt exact');row['active_preview']=active
  c,proof=qualify(nom,stock,stage,active,cur,pp,st,codes,trees_raw,safe,route,tonic);need(proof['qualified']==arow['candidate_proof']['qualified'] and proof['status']==arow['candidate_proof']['status'] and proof['actual_preview_tonic_units']==arow['candidate_proof']['actual_preview_tonic_units'],'actual original native projected qualifier/refusal exact');row['candidate_proof']=proof;reason=stage['status'] if not stage['admitted_to_exact_preview'] else proof['status'];bound_candidate=(pp,st,codes,mapping,bnd,stock)
  if proof['qualified']:selected=c;choice=(pp,st,codes,mapping,bnd);pr=stage['prepared'] if proof['execution_kind']=='joint' else None;kind='committed_source_bound_candidate';reason='qualified_actual_nominated_candidate'
 need(kind==arow['selected_kind'] and reason==arow['reason'],'exact archived original current decision and no new fallback');row.update(selected_kind=kind,reason=reason,selected_preview_sha=selected['sha']);return selected,choice,pr,kind,safe,route,bound_candidate

def commit_original(core,q,m,l,x,cur,tape,tonic,arow,cnt,checkpoint,row,probe_data):
 selected,choice,pr,kind,safe,route,_=probe_data;p,s,cc,mp,bound=choice;nom=row['nomination'];prop=nom['selected'];sub=(prop['zone'],) if kind=='committed_source_bound_candidate' else ();need(eq(scope_state(core,q,m),cur),'complete exact current owner before independently actual original selected commit');require_quiescent_prediction_credit(core.spiking_language_loop,'Y621 original replay selected commit');decision=propose(p,s,safe,sub,'correct');sc=Scope(**selected['scope']);_,actual=execute_current(core,q,m,cc,p,s,x,decision,sc,'committed',cnt,checkpoint,pr,bool(sub and pr is None),cur['resource']);row['actual']=actual;row['actual_scope']=dict(owner_sha=sc.owner_sha,root_sha=sc.root_sha,tick=sc.tick,action_sha=sc.action_sha);need(digest(actual)==selected['sha'] and same_archive_raw(actual,arow['actual']),'actual original selected native raw parity and archived physical exact');u=actual['actual_tonic_units'];need(type(u) is int and 0<=u<=TICK_CAP and tonic+u<=TOTAL_CAP,'actual original cumulative tonic');after,ns,cust=advance(q,m,l,tuple(c.dendrite for c in core.moe_cortex.columns),p,s,cc,mp,actual['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bound);need(same_physical_ledger(asdict(after),arow['post_ledger']) and eq(asdict(ns),arow['post_state']) and cust['actual_added_count']==arow['custody']['actual_added_count'] and eq(cust['actual_spent'],arow['custody']['actual_spent']),'exact old actual original measured/seen/spent/budget/clock, chain owner scope may differ separately');upd=tape.advance_after_commit(nom,row['shadow'],actual,selected['sha'],kind);need(upd['model_after_sha']==arow['model_update']['model_after_sha'] and eq(upd['stock_event'],arow['model_update']['stock_event']) and eq(upd['committed_treated_event'],arow['model_update']['committed_treated_event']),'exact original prequential past shadow model state');row.update(custody=cust,post_ledger=asdict(after),post_state=asdict(ns),model_update=upd,actual_tonic_spent=tonic+u,archive_physical_ledger_exact=True,archive_ledger_full_seal_equal=after.seal==arow['post_ledger']['seal']);return after,p,ns,cc,mp,tonic+u
