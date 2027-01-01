"""Cross-process native physical receipt comparison and zero-dose custody.
Only explicit owner-scope derived hashes normalized cross-process;
same-run preview/commit must retain raw exact digest."""
from dataclasses import replace
from fractions import Fraction as F
import copy
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair,unpack
from experiments.knowledge_core_unification.yellow.y562.epoch import validate,_seal
from experiments.knowledge_core_unification.yellow.y557.plan import propose,transition,verify
from experiments.knowledge_core_unification.yellow.y584.resources import need
def eq(a,b):return digest(a)==digest(b)
def _scope(s):
 return {k:v for k,v in s.items() if k!='owner_sha'}
def _pre(p):
 if p is None:return None
 return {**{k:v for k,v in p.items() if k not in ('sha','scope')},'scope':_scope(p['scope'])}
def _approval(p):
 return None if p is None else {k:v for k,v in p.items() if k not in ('sha','stage_sha','current_sha')}
def _after(p):
 return None if p is None else {k:v for k,v in p.items() if k not in ('sha','stage_sha','approval_sha')}
def physical_projection(raw):
 """Normalize exactly owner-dependent stamps for archive reproduction;
 all actual tensors/inputs, scopes root/action/tick, branch/readback,
 comparator/pool pins, true resource observations and decision retained."""
 z=copy.deepcopy(raw);z.pop('stage_sha',None)
 for r in z['local_rows']:
  if r is not None:r['pre']=_pre(r['pre']);r['approval']=_approval(r['approval']);r['after']=_after(r['after'])
 for r in z['stock_rows']:
  if r is not None:r.pop('sha');r['pre']=_pre(r['pre'])
 if z['joint_local_group'] is not None:
  z['joint_local_group'].pop('sha');z['joint_local_group'].pop('stage_sha')
 r=z['resource'];r.pop('sha');r['scope']=_scope(r['scope'])
 return z
def archive_original_exact(observed,archived,archival_full_owner_equal):
 physical=eq(physical_projection(observed),physical_projection(archived));need(physical,'archival original exact native physical receipt mismatch')
 raw=eq(observed,archived)
 if archival_full_owner_equal:need(raw,'archival full owner equal but raw original receipt differs')
 return dict(physical_receipt_exact=physical,full_raw_exact=raw,archival_full_owner_equal=archival_full_owner_equal,normalization='only owner_scope and dependent receipt/stage SHA across process, never native tensors/decision/clock/root/resource')
def shadow_exact(observed,archived):
 """Original/alternate no-dose shadow plans differ structurally, compare
 actual native frame/resource state and exact zero physical branch/tonic."""
 a=observed['receipt'];b=archived['receipt'];need(eq(a['frame'],b['frame']) and eq(observed['resource']['post'],archived['resource']['post']) and eq(observed['resource']['load_witness'],archived['resource']['load_witness']) and observed['actual_tonic_units']==archived['actual_tonic_units']==0 and not any(a['qualified']) and not any(b['qualified']) and all(v is None or F(*v['mass'])==0 for v in a['deliveries']+b['deliveries']),'archival actual stock shadow native route/chem/observed load/same zero dose mismatch')
 return True
def append_no_dose(q,m,l,plan,state,record):
 """Actual one-tick no-dose continuation, original global clock advances,
 same measured prefix/actual branch spent; no factual authority."""
 v,seen=validate(q,m,l);packet=q.validate(m);need(verify(plan) and plan.source_pin==l.source_pin and plan.h_sha==l.h_sha and plan.scale==l.scale and state.next_tick==l.next_tick and l.next_tick<=l.start_tick+l.max_ticks,'same current immutable ledger scope')
 d=record['decision'];need(d['mode']=='correct' and tuple(d['subset'])==() and d['tick']==l.next_tick and eq(d,propose(plan,state,tuple(d['safe']),(),'correct')),'identical next native no-drive decision')
 ns,r=transition(plan,state,d,record['deliveries'],record['frame'],record['readback']);need(eq(r,record) and not any(r['qualified']) and F(*ns.spent)==F(*state.spent) and all(v is None or F(*v['mass'])==0 for v in r['deliveries']),'actual no positive branch dose or new factual observation')
 chain=digest([l.chain,plan.identity,r['chain'],l.next_tick,'actual_no_drive']);out=replace(l,next_tick=ns.next_tick,epoch_ids=(*l.epoch_ids,digest([plan.identity,l.next_tick,l.chain,'actual_no_drive'])),chain=chain,seal='')
 out=replace(out,seal=_seal(out));v2,s2=validate(q,m,out);need(v2.tobytes()==v.tobytes() and s2.tobytes()==seen.tobytes() and out.spent==l.spent and out.budget==l.budget and q.validate(m).payload==packet.payload,'no-drive never resets clock/dose or changes previous factual custody');return out
def delta_state(a,b):
 keys=('atp','ado','zone_load','effective_load','previous_load','previous_ca_by_zone')
 return {**{k:[float(y)-float(x) for x,y in zip(a[k],b[k],strict=True)] for k in keys},'global_ado':float(b['global_ado'])-float(a['global_ado']),'previous_ca':float(b['previous_ca'])-float(a['previous_ca'])}
def compare_qualified(a,b,lock):
 need(a['status']==b['status']=='qualified_current_and_next_no_drive' and a['owner_sha']==b['owner_sha'] and a['root_sha']==b['root_sha'] and a['requested_facts_sha']==b['requested_facts_sha']==lock['requested_facts_sha'] and a['current_tick']==b['current_tick']==lock['tick'] and a['next_tick']==b['next_tick']==lock['tick']+1 and a['stimulus_sha']==b['stimulus_sha'],'same current actual root/same requested fact set and next identical native stimulus')
 need(a['actual_ledger']['budget']==b['actual_ledger']['budget']==lock['original_global_budget'] and a['actual_ledger']['after_no_drive_spent']==a['actual_ledger']['current_spent'] and b['actual_ledger']['after_no_drive_spent']==b['actual_ledger']['current_spent'],'immutable global actual dose and no-dose next tick')
 a0=a['committed']['resource']['post'];b0=b['committed']['resource']['post'];a1=a['next']['resource']['post'];b1=b['next']['resource']['post']
 need(a1['zone_load']==a0['previous_load'] and b1['zone_load']==b0['previous_load'],'actual causal delay prior model load applied in next identical neutral tick')
 return dict(status='actual_combined_geometry_dose_same_fact_pair',source_facts=lock['requested_coordinates'],current_branch_mass=[a['actual_ledger']['current_mass'],b['actual_ledger']['current_mass']],current_tonic_units=[a['committed']['actual_tonic_units'],b['committed']['actual_tonic_units']],remaining_global_branch_budget=[a['actual_ledger']['remaining_budget'],b['actual_ledger']['remaining_budget']],remaining_nominal_pending=[a['actual_ledger']['remaining_nominal_pending'],b['actual_ledger']['remaining_nominal_pending']],actual_current_factual_error=[a['actual_ledger']['measured_error'],b['actual_ledger']['measured_error']],current_post_delta_alt_minus_original=delta_state(a0,b0),next_no_drive_delta_alt_minus_original=delta_state(a1,b1),same_current_mass=a['actual_ledger']['current_mass']==b['actual_ledger']['current_mass'],same_next_stimulus=True,same_actual_elapsed=True,physical_authority=False,energy_authority=False,pure_geometry_authority=False,complete_route_authority=False)
