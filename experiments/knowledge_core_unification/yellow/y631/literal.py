"""Precommit literal source field guard from independently replayed actual
native *preview* readback. Projects bytes only; never appends/commits a
ledger or issues physical authority. Existing actual raw parity/custody
mandatory afterward. No native writes or tolerance change.
"""
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import validate
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack
from experiments.knowledge_core_unification.yellow.y557.plan import propose,transition
from experiments.knowledge_core_unification.yellow.y561.staged import Scope
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from experiments.knowledge_core_unification.yellow.y596.screen import archive_representation
from experiments.knowledge_core_unification.yellow.y600.custody import suffix
SOURCE_TOL=1e-4

def eq(a,b):return digest(a)==digest(b)
def _positions(mapping):return {(z,o+k):(i,k) for i,(z,o) in enumerate(zip(mapping['facet_zone'],mapping['facet_offset'],strict=True)) for k in range(4)}
def _wrapped(preview,cur,d,tick):
 sc=asdict(Scope(cur['owner_sha'],cur['root_sha'],d['sha'],tick,4,'observed_current'));need(preview['sha']==digest(preview['raw']) and eq(preview['scope'],sc) and preview['physical_authority'] is False and preview['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True),'exact same-current actual native preview raw scope/complete rollback');return sc

def projected_literal(q,m,l,plan,state,receipt,obligations,scope_sha):
 """Pure hypothetical literal numeric projection, deliberately separate
 from any actual ledger append. Caller must independently authorize source
 mapping and authenticate actual preview raw/branch/local provenance.
 `obligations`: (facet,coordinate,zone,readback_index) for exact originally
 requested physical positive factual coordinates. Synthetic tests possible;
 never qualifies native facts or actual source storage.
 """
 h=q.validate(m).h();old,seen=validate(q,m,l);d=receipt['decision'];sub=tuple(d['subset']);need(sub and d['mode']=='correct' and d['tick']==l.next_tick==state.next_tick and plan.source_pin==l.source_pin and plan.h_sha==l.h_sha and plan.scale==l.scale and eq(d,propose(plan,state,tuple(d['safe']),sub,'correct')),'exact immutable source/clock/scale/current candidate decision');ns,r=transition(plan,state,d,receipt['deliveries'],receipt['frame'],receipt['readback']);need(eq(r,receipt),'exact independently deterministic physical transition replay; synthetic arithmetic never actual proof');old_count=int(seen.sum());pending=(h>0)&~seen;facts={(i,j) for i,j,z,k in obligations};keys={(z,k) for i,j,z,k in obligations};need(len(facts)==len(keys)==len(obligations)>0 and all(type(i) is type(j) is type(z) is type(k) is int and 0<=i<h.shape[0] and 0<=j<h.shape[1] and z in sub and 0<=k<len(plan.gains[z]) and pending[i,j] for i,j,z,k in obligations),'unique original positive unobserved fact/readback coordinate');facets={i for i,j in facts};need(facts=={(i,int(j)) for i in facets for j in np.flatnonzero(pending[i])},'all positive coordinates of each requested original whole unobserved facet');need(all({k for i,j,z,k in obligations if z==zz}==set(plan.batches[zz][state.cursor[zz]].branches) for zz in sub),'exact requested physical branch support complete')
 base=dict(scope_sha=scope_sha,source_pin=l.source_pin,h_sha=l.h_sha,old_ledger_seal=l.seal,old_measured_sha=l.measured['sha'],old_seen_sha=l.seen['sha'],old_observed_count=old_count,requested_literal_count=len(facts),requested_facts_sha=digest(sorted(facts)),branch_receipt_sha=digest(receipt),source_tolerance=SOURCE_TOL,actual_fact_count=0,actual_ledger_write=False,physical_authority=False,custody_authority=False,actual_commit_and_existing_custody_required=True)
 if not all(r['qualified'][z] for z in sub):return stamp(dict(base,status='preview_branch_event_or_support_refused',literal_projection_eligible=False,projected_literal_count=0))
 v=old.copy();s2=seen.copy();errors=[];valid_values=True
 for i,j,z,k in obligations:
  read=r['readback'][z];need(read is not None and len(read)==len(plan.gains[z]),'structured measured branch readback, not nominal q*g');value=float(read[k])/l.scale;v[i,j]=value;s2[i,j]=True;valid_values&=bool(np.isfinite(v[i,j]) and v[i,j]>0);errors.append(float(abs(v[i,j]-h[i,j])))
 old_exact=v[seen].tobytes()==old[seen].tobytes() and np.all(s2[seen]);need(old_exact and int(s2.sum())==old_count+len(facts) and set(zip(*np.nonzero(s2&~seen)))==facts and q.validate(m).h_sha==l.h_sha,'pure hypothetical new facts only; previous measured bytes and factual h intact');err=max(errors) if valid_values else None;total=float(np.max(abs(v[s2]-h[s2]),initial=0)) if valid_values else None;ok=bool(valid_values and err<=SOURCE_TOL and total<=SOURCE_TOL)
 return stamp(dict(base,status='literal_preview_projection_within_bound' if ok else 'literal_preview_projection_refused',reason='within_existing_literal_bound' if ok else 'nonpositive_or_nonfinite_literal' if not valid_values else 'measured_literal_error_exceeds_existing_bound',literal_projection_eligible=ok,projected_literal_count=len(facts),projected_observed_count=int(s2.sum()),projected_max_new_error=err,projected_max_total_error=total,projected_measured_sha=pack(v)['sha'] if valid_values else None,projected_seen_sha=pack(s2)['sha'],previous_bytes_exact=True))

def ordinary(q,m,l,trees,plan,state,codecs,mapping,cur,safe,route,preview,trees_raw,prepared=None,probe=False):
 """Independent actual original candidate preview verification; no fake
 standard ledger advancement. Same whole-suffix authority, numerical
 projected literal readback only, no source facts granted."""
 b=suffix(q,m,l,trees,plan,state,codecs,mapping);raw=preview['raw'];r=raw['receipt'];d=r['decision'];sub=tuple(d['subset']);need(cur['clock']==[l.next_tick-1]*2 and cur['source_pin']==l.source_pin and cur['h_sha']==l.h_sha and tuple(r['frame']['active'])==tuple(route) and tuple(d['safe'])==tuple(safe) and sub and eq(d,propose(plan,state,safe,sub,'correct')),'actual ordinary same current source/route/action');sc=_wrapped(preview,cur,d,l.next_tick);_,inv,j=replay(archive_representation(raw),plan,state,codecs,trees_raw,sc,cur['resource'],prepared=prepared,probe=probe);pos=_positions(mapping);ob=[]
 for z in sub:
  batch=plan.batches[z][state.cursor[z]];ob.extend((int(pos[z,k][0]),int(pos[z,k][1]),z,int(kb)) for k,kb in zip(batch.positions,batch.branches,strict=True))
 proof=projected_literal(q,m,l,plan,state,r,ob,digest([preview['sha'],b['sha'],sc]));return stamp(dict(status=proof['status'],mode='ordinary_original_actual_native_preview',preview_sha=preview['sha'],whole_suffix_sha=b['sha'],actual_inverse_checks=inv,actual_local_checks=j,projection=proof,physical_authority=False,actual_ledger_write=False))

def _typed(q,m,l,plan,state,codecs,typed,proof,cur,safe,route,preview,trees_raw,prepared,probe):
 body(typed);body(proof);z=typed['scope']['zone'];raw=preview['raw'];r=raw['receipt'];d=r['decision'];need(cur['clock']==[l.next_tick-1]*2 and cur['source_pin']==l.source_pin and cur['h_sha']==l.h_sha and typed['scope']['owner_sha']==cur['owner_sha'] and typed['scope']['root_sha']==cur['root_sha'] and typed['scope']['tick']==l.next_tick and proof['typed_plan_sha']==plan.identity and proof['typed_map_sha']==typed['sha'] and proof['ledger_seal']==l.seal and proof['old_measured_sha']==l.measured['sha'] and proof['old_seen_sha']==l.seen['sha'] and tuple(r['frame']['active'])==tuple(route) and tuple(d['safe'])==tuple(safe) and tuple(d['subset'])==(z,) and d['targets'][z]['sha']==proof['expected_target_sha'],'actual typed same owner/root/source/ledger/route/safety/current explicit target');sc=_wrapped(preview,cur,d,l.next_tick);_,inv,j=replay(archive_representation(raw),plan,state,codecs,trees_raw,sc,cur['resource'],prepared=prepared,probe=probe);br=raw['branch_rows'][z];de=r['deliveries'][z];need(br is not None and de is not None and br['typed_current_map_sha']==typed['sha'] and br['typed_base_exact'] is True and br['raw_input']['sha']==proof['expected_base_sha']==de['base']['sha'] and eq(de['realized'],typed['new_target']),'actual explicit typed pre-application base/map/exact realized target')
 ob=[]
 for x in typed['entries']:
  i,j0=x['fact'];kb=codecs[z].actual_branches.index(x['new_branch']);need(codecs[z].electrodes[kb]==x['new_electrode'] and F(float(codecs[z].gains[kb]))==F(*x['new_gain_exact']),'exact actual typed positive afferent mapping');ob.append((i,j0,z,kb))
 p=projected_literal(q,m,l,plan,state,r,ob,digest([preview['sha'],proof['sha'],sc]));need(p['requested_facts_sha']==proof['requested_facts_sha'],'exact originally requested typed literal set');return stamp(dict(status=p['status'],mode='typed_actual_native_preview',preview_sha=preview['sha'],typed_map_sha=typed['sha'],actual_inverse_checks=inv,actual_local_checks=j,projection=p,physical_authority=False,actual_ledger_write=False))

def typed_general(q,m,l,trees,pp,st,cc,mp,cur,safe,route,original_stock,trees_raw,bundle,observation,preview,prepared=None,probe=False):
 """Generalized Y623 typed binding independently rederived from actual
 numeric-zero original stock proof. No invocation of append/advance."""
 from experiments.knowledge_core_unification.yellow.y623.authority import prepare
 b,o=prepare(q,m,l,trees,pp,st,cc,mp,cur,safe,route,original_stock,trees_raw,receipt=observation);need(b is not None and eq(o,observation) and b['plan']==bundle['plan'] and b['state']==bundle['state'] and b['codecs']==bundle['codecs'] and eq(b['typed'],bundle['typed']) and eq(b['proof'],bundle['proof']),'exact original actual numeric-refusal and independently rederived typed map/plan, no resealed candidate');return _typed(q,m,l,b['plan'],b['state'],b['codecs'],b['typed'],b['proof'],cur,safe,route,preview,trees_raw,prepared,probe)

def typed_earlier(q,m,l,trees,pp,st,cc,mp,cur,safe,route,original_stock,trees_raw,typed,preview,prepared=None,probe=False):
 """Separate earlier fixed Y621 actual typed scope, not generalized Y623
 authority. Independently re-verify actual old numeric and explicit map."""
 from experiments.knowledge_core_unification.yellow.y621.typed import build_typed
 p,s,c,proof=build_typed(q,m,l,trees,pp,st,cc,mp,cur,safe,route,original_stock,typed);return _typed(q,m,l,p,s,c,typed,proof,cur,safe,route,preview,trees_raw,prepared,probe)
