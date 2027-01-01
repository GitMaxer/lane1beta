"""Bounded same-fact current *stock-only* geometry policy. No actual execution.
No alternate uses a reference failure as authorization; no future/native label
borrowed. Only strict current and non-increasing entire residual nominal dose.
"""
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y557.plan import start,propose
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp,canonical_sig,sig_coords,key,reference_action,solve_current
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified
from .custody import suffix
MAX_ALTERNATIVE_SIGNATURES=8

def reference_spec(q,m,l,trees,p,s,cc,mp,subset,cur,safe,route):
 r=reference_action(q,m,l,trees,safe,route,p,s,mp['facet_zone'],mp['facet_offset'],cc,subset,cur['owner_sha'],cur['root_sha']);sig=canonical_sig(r['reference_signature']);return stamp(dict(id='reference:'+r['sha'],plan_sha=p.identity,action_sha=propose(p,s,safe,subset,'correct')['sha'],subset=list(subset),signature=sig,signature_sha=digest(sig),requested_facts_sha=digest(sorted(sig_coords(sig))),requested_coordinates=len(sig_coords(sig)),current_mass_units=r['reference_mass_units'],region_candidate_sha=None,owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,physical_authority=False))

def check_proof(spec,obs):
 body(spec);body(obs);need(obs['spec_sha']==spec['sha'] and obs['id']==spec['id'] and obs['owner_sha']==spec['owner_sha'] and obs['root_sha']==spec['root_sha'] and obs['action_sha']==spec['action_sha'] and obs['tick']==spec['tick'] and obs['physical_authority'] is False,'exact candidate-specific current stock proof')
 if obs['qualified']:
  need(obs['actual_mass_units']==spec['current_mass_units'] and obs['actual_requested_facts_sha']==spec['requested_facts_sha'] and obs['actual_tonic_units']==0,'actual stock same requested facts and represented dose, no added tonic')
 return obs['qualified']

def select_reference(specs,observations):
 """Existing Y557 reference priority (number of current batches, branch
 dose, subset), but all ≤3 safe observed top2 choices are stock-probed.
 A failed reference never creates an alternative factual obligation.
 """
 need(len(specs)==len(observations)<=3 and len({s['id'] for s in specs})==len(specs) and {s['id'] for s in specs}=={o['id'] for o in observations},'all current reference choices tested, no selective omission')
 ob={o['id']:o for o in observations};qualified=[s for s in specs if check_proof(s,ob[s['id']])];return min(qualified,key=lambda s:(-len(s['subset']),s['current_mass_units'],tuple(s['subset']))) if qualified else None

def eligible_region(region,reference,remaining_nominal,max_alternatives=MAX_ALTERNATIVE_SIGNATURES):
 """Same literal current facts; strict lower current represented branch
 mass and nonincrease entire pending nominal mass; bounded enumeration
 must be complete (no arbitrary top-k truncation)."""
 body(region);body(reference);need(type(max_alternatives) is int and max_alternatives==MAX_ALTERNATIVE_SIGNATURES,'predeclared bounded exact candidate count')
 sig=canonical_sig(reference['signature']);need(canonical_sig(region['reference_signature'])==sig and region['reference_mass_units']==reference['current_mass_units'],'same prequalified original reference signature')
 if not region['complete']:return None,'bounded_geometry_unknown'
 result=[]
 for r in region['region']:
  cs=r['feasible_frontier'];sr=canonical_sig(r['current_signature']);need(sig_coords(sr)==sig_coords(sig),'exact literal current original requested facts not count')
  if sr==sig or r['current_mass_units']>=reference['current_mass_units']:continue
  ok=[c for c in cs if c['mass_units']<=remaining_nominal]
  if not ok:continue
  c=min(ok,key=lambda z:(key(z),z['sha']));need(c['mass_units']>=c['current_mass_units'] and c['current_mass_units']==r['current_mass_units'],'exact physical current and whole residual mass')
  result.append(c)
 if len(result)>max_alternatives:return None,'bounded_candidate_count_unknown'
 return sorted(result,key=lambda c:(c['current_mass_units'],digest(canonical_sig(c['current_signature'])),c['sha'])),None

def alternatives(q,m,l,trees,p,s,cc,mp,ref,reference_observation,cur,safe,route):
 need(check_proof(ref,reference_observation),'same current fully stock-qualified original reference first');sw=suffix(q,m,l,trees,p,s,cc,mp);nominal=unpair(sw['remaining_nominal'])*2**22;need(nominal.denominator==1,'exact represented entire remaining nominal')
 v=solve_current(q,m,l,trees,safe,route,p,s,mp['facet_zone'],mp['facet_offset'],cc,tuple(ref['subset']),cur['owner_sha'],cur['root_sha'],explicit=True);cs,why=eligible_region(v['result'],ref,int(nominal));out=[]
 if cs is not None:
  for c in cs:
   built=_build_verified(q,m,l,trees,v,c['sha']);pp=built['plan'];st=start(pp,l.next_tick-1);sub=built['subset'];sig=canonical_sig(built['signature']);bound=suffix(q,m,l,trees,pp,st,built['codecs'],built['mapping']);need(unpair(bound['remaining_nominal'])*2**22==c['mass_units'] and c['mass_units']<=nominal and sig_coords(sig)==sig_coords(canonical_sig(ref['signature'])) and c['current_mass_units']<ref['current_mass_units'],'same factual physical region, strict current lower, entire residual no more')
   spec=stamp(dict(id='remap:'+c['sha'],plan_sha=pp.identity,action_sha=propose(pp,st,safe,sub,'correct')['sha'],subset=list(sub),signature=sig,signature_sha=digest(sig),requested_facts_sha=ref['requested_facts_sha'],requested_coordinates=ref['requested_coordinates'],current_mass_units=c['current_mass_units'],residual_nominal_units=c['mass_units'],reference_full_nominal_units=int(nominal),region_candidate_sha=c['sha'],owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,physical_authority=False));out.append((spec,pp,st,built['codecs'],built['mapping'],bound,built))
 return out,stamp(dict(status='bounded_exact_alternatives' if why is None else why,source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,reference_sha=ref['sha'],reference_observation_sha=reference_observation['sha'],region_sha=v['result']['sha'],region_complete=v['result']['complete'],reference_full_nominal_units=int(nominal),candidates=[x[0] for x in out],physical_authority=False)),v

def select_dynamic(reference,ref_obs,region_receipt,observations):
 body(region_receipt);need(check_proof(reference,ref_obs) and region_receipt['reference_sha']==reference['sha'] and region_receipt['reference_observation_sha']==ref_obs['sha'],'same current actual stock qualified reference')
 specs=region_receipt['candidates'];need(len(specs)==len(observations)<=MAX_ALTERNATIVE_SIGNATURES and len({s['id'] for s in specs})==len(specs) and {s['id'] for s in specs}=={o['id'] for o in observations},'all bounded exact eligible alternative signatures observed, no subset selection after outcomes')
 ob={x['id']:x for x in observations};qq=[]
 for s in specs:
  need(s['requested_facts_sha']==reference['requested_facts_sha'] and s['current_mass_units']<reference['current_mass_units'] and s['residual_nominal_units']<=region_receipt['reference_full_nominal_units'] and s['root_sha']==reference['root_sha'] and s['owner_sha']==reference['owner_sha'] and s['tick']==reference['tick'] and s['ledger_seal']==reference['ledger_seal'],'strict current lower, full residual no larger, exact same requested original facts/current root')
  if check_proof(s,ob[s['id']]):qq.append(s)
 best=min(qq,key=lambda s:(s['current_mass_units'],s['signature_sha'],s['id'])) if qq else reference
 return stamp(dict(status='same_fact_lower_dose_preview_only' if best is not reference else 'retain_current_reference_preview_only',selected_id=best['id'],reference_id=reference['id'],reference_sha=reference['sha'],region_receipt_sha=region_receipt['sha'],qualified_alternatives=[x['id'] for x in qq],observed_ids=[x['id'] for x in observations],current_nominal_saving_units=reference['current_mass_units']-best['current_mass_units'],physical_authority=False,actual_commit_required=True))
