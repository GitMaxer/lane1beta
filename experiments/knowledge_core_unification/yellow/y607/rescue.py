"""No-current-reference stock-only rescue, detached specification/selection.
A nominal location anchor is never an observed/delivered native reference.
Exactly current physical stock receipt then independent commit required.
"""
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import validate
from experiments.knowledge_core_unification.yellow.y557.plan import start,choices,propose
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp,canonical_sig,sig_coords,key,make_signature,search,solve_current
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified
from experiments.knowledge_core_unification.yellow.y600.custody import suffix
from experiments.knowledge_core_unification.yellow.y600.policy import reference_spec,select_reference,check_proof,MAX_ALTERNATIVE_SIGNATURES

def structural_choices(q,m,l,trees,p,s,cc,mp,cur,safe,route):
 return [reference_spec(q,m,l,trees,p,s,cc,mp,z['subset'],cur,safe,route) for z in choices(p,s,safe) if set(z['subset'])<=set(route)]

def named_obligation(q,m,l,p,s,mp,bound):
 """One actual unobserved head facet, minimum original facet ID independent
 of candidate outcomes, amplitude, future route and current spike labels.
 Existing current plan order is used; not an invented reference signature.
 """
 _,seen=validate(q,m,l);h=q.validate(m).h();pending=(h>0)&~seen;pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(mp['facet_zone'],mp['facet_offset'],strict=True)) for k in range(4)};heads=[]
 for z,j in enumerate(s.cursor):
  if j==len(p.batches[z]):continue
  b=p.batches[z][j];fs={}
  for k in b.positions:
   i,jj=pos[z,k];need(pending[i,jj],'only actual current original pending head coordinate');fs.setdefault(i,set()).add(jj)
  for i,coords in fs.items():need(coords==set(np.flatnonzero(pending[i])),'literal whole original head facet');heads.append((i,z,tuple(sorted(coords))))
 need(heads and len({i for i,z,c in heads})==len(heads),'explicit actual original whole head facets')
 i,z,cs=min(heads,key=lambda t:t[0]);return stamp(dict(kind='original_pending_head_obligation_no_observed_reference',requested=[i],requested_facts_sha=digest([(i,j) for j in cs]),requested_coordinates=len(cs),original_zone=z,source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,source_suffix_sha=bound['sha'],all_head_facets=sorted(heads),physical_authority=False,actual_reference_observed=False))

def nominal_region(q,m,l,trees,p,s,cc,mp,cur,safe,route,obligation):
 """Construct an admissible nominal anchor only to parameterize the exact
 Y590 signature search. Search's `reference` field is NOT an observed
 current action: no old native reference authority or custody is inferred.
 """
 body(obligation);bound=suffix(q,m,l,trees,p,s,cc,mp);need(digest(obligation)==digest(named_obligation(q,m,l,p,s,mp,bound)),'same explicit original pending head obligation')
 _,seen=validate(q,m,l);packet=q.validate(m);h=packet.h();pend=(h>0)&~seen;entries=tuple(valid(t) for t in trees);ids=tuple(obligation['requested']);size=obligation['requested_coordinates'];anchors=[]
 for z in sorted(route):
  if not safe[z] or len(entries[z])<max(3,size):continue
  groups=tuple(ids if zz==z else () for zz in range(4));sig=make_signature(h,pend,groups,entries,l.scale)
  if sig is not None:anchors.append(sig)
 if not anchors:return None,'no_safe_active_nominal_whole_facet_anchor'
 anchor=min(anchors);need(digest(sorted(sig_coords(anchor)))==obligation['requested_facts_sha'],'nominal anchor exact existing whole original facet; no fake actual reference')
 r=search(h,seen,entries,tuple(safe),tuple(route),l.scale,unpair(l.budget)-unpair(l.spent),l.start_tick+l.max_ticks-l.next_tick+1,ids,anchor,explicit=True)
 scope=dict(source_pin=l.source_pin,h_sha=l.h_sha,ledger_chain=l.chain,ledger_seal=l.seal,owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,tree_pins=[BranchCodec.pin(t) for t in trees]);w=stamp(dict(scope=scope,result=r,obligation=obligation,nominal_anchor=anchor,nominal_anchor_only=True,actual_reference_observed=False,physical_authority=False,existing_y562_append_permission=False,existing_y585_append_permission=False));return w,None

def enumerate_region(witness,request_sha,full_nominal,exclude_sig=None):
 body(witness);r=witness['result'];body(r)
 if not r['complete']:return None,'bounded_geometry_unknown'
 candidates=[]
 for rg in r['region']:
  sig=canonical_sig(rg['current_signature']);need(digest(sorted(sig_coords(sig)))==request_sha,'exact same literal structural or location obligation facts')
  if exclude_sig is not None and sig==exclude_sig:continue
  cs=[c for c in rg['feasible_frontier'] if c['mass_units']<=full_nominal]
  if not cs:continue
  c=min(cs,key=lambda x:(key(x),x['sha']));need(c['mass_units']>=c['current_mass_units'] and c['mass_units']<=full_nominal,'whole remaining nominal cost never increases');candidates.append(c)
 if len(candidates)>MAX_ALTERNATIVE_SIGNATURES:return None,'bounded_candidate_count_unknown'
 return sorted(candidates,key=lambda c:(c['forced_lower_ticks'],c['mass_units'],c['current_mass_units'],digest(canonical_sig(c['current_signature'])))),None

def build_rescue(q,m,l,trees,p,s,cc,mp,cur,safe,route,refs,observations):
 """Only after all actual current stock references fail. If no safe active
 structural reference exists, explicit one-head facet nominal request only.
 This is a new bounded experimental policy, not Y600 lower-dose tuning.
 """
 expected=structural_choices(q,m,l,trees,p,s,cc,mp,cur,safe,route);need(digest(expected)==digest(refs),'all actual current structural choices fixed before stock outcomes')
 need(select_reference(refs,observations) is None,'no rescue while any actual current stock reference qualifies')
 bound=suffix(q,m,l,trees,p,s,cc,mp);nom=unpair(bound['remaining_nominal'])*2**22;need(nom.denominator==1,'exact existing whole remaining nominal dose');exclude=None
 if refs:
  ref=min(refs,key=lambda z:(-len(z['subset']),z['current_mass_units'],tuple(z['subset'])));ob=next(x for x in observations if x['id']==ref['id']);need(not check_proof(ref,ob),'preselected structural original request actual stock refused')
  exclude=canonical_sig(ref['signature']);req=stamp(dict(kind='structural_current_reference_actual_stock_refused',request_spec=ref,failed_stock_proof_sha=ob['sha'],requested_facts_sha=ref['requested_facts_sha'],requested_coordinates=ref['requested_coordinates'],actual_reference_observed=True,actual_reference_qualified=False,physical_authority=False));w=solve_current(q,m,l,trees,safe,route,p,s,mp['facet_zone'],mp['facet_offset'],cc,tuple(ref['subset']),cur['owner_sha'],cur['root_sha'],explicit=True);why=None
 else:req=named_obligation(q,m,l,p,s,mp,bound);w,why=nominal_region(q,m,l,trees,p,s,cc,mp,cur,safe,route,req)
 out=[];cs=None
 if w is not None:cs,why=enumerate_region(w,req['requested_facts_sha'],int(nom),exclude)
 if cs is not None:
  for c in cs:
   built=_build_verified(q,m,l,trees,w,c['sha']);pp=built['plan'];st=start(pp,l.next_tick-1);sub=built['subset'];sig=canonical_sig(built['signature']);sw=suffix(q,m,l,trees,pp,st,built['codecs'],built['mapping']);need(digest(sorted(sig_coords(sig)))==req['requested_facts_sha'] and unpair(sw['remaining_nominal'])*2**22==c['mass_units'] and c['mass_units']<=nom,'exact existing literal whole pending facts and global no larger whole residual')
   spec=stamp(dict(id='rescue:'+c['sha'],plan_sha=pp.identity,action_sha=propose(pp,st,safe,sub,'correct')['sha'],subset=list(sub),signature=sig,signature_sha=digest(sig),requested_facts_sha=req['requested_facts_sha'],requested_coordinates=req['requested_coordinates'],current_mass_units=c['current_mass_units'],residual_nominal_units=c['mass_units'],forced_lower_ticks=c['forced_lower_ticks'],region_candidate_sha=c['sha'],owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,physical_authority=False));out.append((spec,pp,st,built['codecs'],built['mapping'],sw,built))
 receipt=stamp(dict(status='bounded_exact_rescue_specifications' if why is None else why,kind=req['kind'],request=req,source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,reference_spec_shas=[x['sha'] for x in refs],reference_observation_shas=[x['sha'] for x in observations],full_pending_nominal_units=int(nom),region_result_sha=w['result']['sha'] if w else None,region_complete=w['result']['complete'] if w else None,nominal_anchor_only=bool(not refs),candidates=[x[0] for x in out],physical_authority=False));return out,receipt,w

def select_rescue(receipt,observations):
 body(receipt);specs=receipt['candidates'];need(len(specs)==len(observations)<=MAX_ALTERNATIVE_SIGNATURES and len({s['id'] for s in specs})==len(specs) and {s['id'] for s in specs}=={o['id'] for o in observations},'all bounded exact rescue signature stock probes, no outcome-based removal')
 ob={o['id']:o for o in observations};qualified=[]
 for sp in specs:
  need(sp['owner_sha']==receipt['owner_sha'] and sp['root_sha']==receipt['root_sha'] and sp['tick']==receipt['tick'] and sp['ledger_seal']==receipt['ledger_seal'] and sp['requested_facts_sha']==receipt['request']['requested_facts_sha'] and sp['residual_nominal_units']<=receipt['full_pending_nominal_units'],'exact same observed root literal obligation and immutable whole remaining cost')
  if check_proof(sp,ob[sp['id']]):qualified.append(sp)
 best=min(qualified,key=lambda s:(s['forced_lower_ticks'],s['residual_nominal_units'],s['current_mass_units'],s['signature_sha'],s['id'])) if qualified else None
 return stamp(dict(status='same_fact_rescue_actual_stock_preview_only' if best else 'no_qualified_rescue_stock_no_drive',receipt_sha=receipt['sha'],selected_id=best['id'] if best else None,qualified_ids=[s['id'] for s in qualified],physical_authority=False,actual_commit_required=True))
