"""One-current explicit typed carrier plus ordinary residual continuation.
No physical authority: actual stock/current branch proofs/preview/commit
are mandatory external observations. No altered strongest-map verification,
no future standard batch edits, no synthetic standard cursor advancement.
"""
from dataclasses import dataclass,asdict,replace
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import validate,_seal
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack,unpack,pair,unpair,exact_sum,Batch
from experiments.knowledge_core_unification.yellow.y557.plan import verify,material,start,transition,propose
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import SparseCodec
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y600.custody import suffix
from experiments.knowledge_core_unification.yellow.y619.mapping import positive_entries,Q
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from experiments.knowledge_core_unification.yellow.y596.screen import archive_representation
from .search import choose_mapping

def eq(a,b):return digest(a)==digest(b)

def _position_map(mapping):return {(zz,j+k):(i,k) for i,(zz,j) in enumerate(zip(mapping['facet_zone'],mapping['facet_offset'],strict=True)) for k in range(4)}
def _plan(p,**kw):
 out=replace(p,**kw,identity='');out=replace(out,identity=digest(material(out)));verify(out);return out

def _scope(cur,z,l,q,pp,stock,de,target,safe,route):
 return dict(owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,zone=z,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,source_address=list(q.address),old_plan_sha=pp.identity,original_stock_probe_sha=stock['sha'],actual_base_sha=de['base']['sha'],old_target_sha=target['sha'],original_ledger_seal=l.seal,actual_current_route=list(route),current_safe=list(safe))

def observed(q,m,l,trees,pp,st,cc,mp,cur,safe,route,stock,trees_raw):
 """Original current actual nominal branch failure, independently replayed
 native raw. Special rescue triggered ONLY by zero actual represented dose
 on numeric_refusal, never physical spike/Mesh/chemistry/local cap refusal.
 """
 v,seen=validate(q,m,l);packet=q.validate(m);raw=stock['raw'];r=raw['receipt'];d=r['decision'];sub=tuple(d['subset']);need(len(sub)==1 and type(sub[0]) is int and 0<=sub[0]<len(cc),'one original nominated current zone only');z=sub[0]
 # Scope shape stays native Y561 exactly; no guessed app-specific keys.
 from experiments.knowledge_core_unification.yellow.y561.staged import Scope
 sc=asdict(Scope(cur['owner_sha'],cur['root_sha'],d['sha'],l.next_tick,4,'observed_current'));ob=suffix(q,m,l,trees,pp,st,cc,mp);need(z in route and safe[z] and cur['clock']==[l.next_tick-1]*2 and cur['source_pin']==l.source_pin and cur['h_sha']==l.h_sha and tuple(r['frame']['active'])==tuple(route) and d['mode']=='correct' and eq(d,propose(pp,st,safe,sub,'correct')) and stock['sha']==digest(raw) and eq(stock['scope'],sc) and stock['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True) and raw['actual_tonic_units']==0,'actual current original candidate stock preview scope/root rollback/zero tonic');_,inv,j=replay(archive_representation(raw),pp,st,cc,trees_raw,sc,cur['resource'],probe=True)
 de=r['deliveries'][z];br=raw['branch_rows'][z];target=d['targets'][z];need(de is not None and br is not None and de['status']=='numeric_refusal' and F(*de['mass'])==0 and np.count_nonzero(unpack(de['configured']))==np.count_nonzero(unpack(de['realized']))==0 and br['raw_input']['sha']==de['base']['sha'] and raw['measured_branch'][z] is None and not any(r['qualified']) and all(a is None or F(*a['mass'])==0 for a in r['deliveries']),'genuine original exact numeric-refusal, actual zero delivered branch all zones, no granted physical fact');old=cc[z];need(type(old) is SparseCodec,'original unchanged strongest-map authority');old.verify(trees[z]);b=pp.batches[z][st.cursor[z]];h=packet.h();pos=_position_map(mp);chs=[];tar=unpack(target)
 for k,kb,e in zip(b.positions,b.branches,b.electrodes,strict=True):
  i,j=pos[z,k];u=F(float(tar[e]))*Q;need(h[i,j]>0 and not seen[i,j] and u.denominator==1 and u>0 and old.electrodes[kb]==e,'actual original unseen literal fact position/branch/nominal dose');chs.append(dict(fact=[i,j],value=float(h[i,j]),branch=old.actual_branches[kb],electrode=e,gain=old.gains[kb],old_units=int(u)))
 facets={x['fact'][0] for x in chs};need(len(facets)==1 and 1<=len(chs)<=4 and {tuple(x['fact']) for x in chs}=={(i,int(j)) for i in facets for j in np.flatnonzero((h[i]>0)&~seen[i])},'exact one original whole facet, no partial position or invented fact');full=unpair(ob['remaining_nominal'])*Q;remain=unpair(ob['remaining_budget'])*Q;need(full.denominator==remain.denominator==1 and full<=remain and unpair(b.mass)*Q==sum(c['old_units'] for c in chs),'exact old whole pending nominal and global remaining budget');scope=_scope(cur,z,l,q,pp,stock,de,target,safe,route)
 result=choose_mapping(trees[z],unpack(de['base']),unpack(target),chs,scope,pp.scale,pp.branch_tol,int(full),int(remain));return stamp(dict(status=result['status'],old_suffix=ob,observed_stock_sha=stock['sha'],actual_stock_inverse_checks=inv,actual_stock_local_checks=j,scope=scope,requested_facts_sha=digest(sorted(tuple(x['fact']) for x in chs)),requested_coordinates=len(chs),old_current_units=sum(ch['old_units'] for ch in chs),old_pending_units=int(full),remaining_global_units=int(remain),search=result,physical_authority=False))

@dataclass(frozen=True)
class TypedBatchCodec:
 positions:tuple;actual_branches:tuple;electrodes:tuple;gains:tuple;width:int;physical_k:int;k:int;tree_sha:str;map_sha:str;old_codec:SparseCodec;typed:dict
 def verify(self,tree):
  old=self.old_codec;need(type(old) is SparseCodec,'original strongest SparseCodec unchanged');old.verify(tree);body(self.typed);t=self.typed;need(t['kind']=='explicit_new_typed_current_positive_afferent_map_only' and t['mode'] in ('permute_same_branch_set','same_physical_branch') and t['physical_authority'] is t['existing_SparseCodec_authority'] is False and self.tree_sha==old.tree_sha==BranchCodec.pin(tree)==t['tree_sha'],'explicit distinct typed current tree scope');entries=positive_entries(tree);ee=list(old.electrodes);gg=list(old.gains);used=set();origin=set()
  for x in t['entries']:
   ob=x['original_branch'];oe=x['original_electrode'];b=x['new_branch'];e=x['new_electrode'];g=F(*x['new_gain_exact']);need(ob in old.actual_branches and oe==old.electrodes[old.actual_branches.index(ob)] and ob not in origin and b not in used and b in old.actual_branches and any(e0==e and g0==g for e0,g0 in entries[b]),'actual same masked positive branch/electrode/gain and original strongest map membership');need(t['mode']!='same_physical_branch' or ob==b,'same-branch explicit mode cannot permute');k=old.actual_branches.index(b);ee[k]=e;gg[k]=float(g);used.add(b);origin.add(ob)
  need(1<=len(used)<=4 and used==origin and len(used)==len(t['entries']) and self.positions==old.positions and self.actual_branches==old.actual_branches and self.electrodes==tuple(ee) and self.gains==tuple(gg) and self.width==old.width and self.physical_k==old.physical_k and self.k==old.k and self.map_sha==digest(['Y623_EXPLICIT_TYPED_CURRENT_ONLY',old.map_sha,t['sha'],list(ee),list(gg)]),'exact explicit new current map, every other branch unchanged');return True

def make_codec(tree,old,typed):
 old.verify(tree);body(typed);ee=list(old.electrodes);gg=list(old.gains)
 for x in typed['entries']:
  j=old.actual_branches.index(x['new_branch']);ee[j]=x['new_electrode'];gg[j]=float(F(*x['new_gain_exact']))
 c=TypedBatchCodec(old.positions,old.actual_branches,tuple(ee),tuple(gg),old.width,old.physical_k,old.k,old.tree_sha,digest(['Y623_EXPLICIT_TYPED_CURRENT_ONLY',old.map_sha,typed['sha'],ee,gg]),old,typed);c.verify(tree);return c

def prepare(q,m,l,trees,pp,st,cc,mp,cur,safe,route,stock,trees_raw,receipt=None):
 """Distinct one-current ephemeral typed carrier. Original standard suffix
 and future batches retained, never given old-codec authority."""
 ob=observed(q,m,l,trees,pp,st,cc,mp,cur,safe,route,stock,trees_raw);need(receipt is None or eq(receipt,ob),'exact immutable observed/search proof');t=ob['search']['candidate']
 if ob['status']!='exact_typed_nominal_candidate_only':need(t is None,'unknown or exact no-map never admit');return None,ob
 body(t);z=ob['scope']['zone'];oldb=pp.batches[z][st.cursor[z]];c=make_codec(trees[z],cc[z],t);pos=_position_map(mp);byfact={tuple(a['fact']):a for a in t['entries']};need(set(byfact)=={pos[z,k] for k in oldb.positions} and digest(sorted(byfact))==ob['requested_facts_sha'],'exact same original whole facet and all original positions');br=[];es=[]
 for pp0 in oldb.positions:
  a=byfact[pos[z,pp0]];kb=c.actual_branches.index(a['new_branch']);need(c.electrodes[kb]==a['new_electrode'] and F(float(c.gains[kb]))==F(*a['new_gain_exact']),'exact explicit candidate physical gain');br.append(kb);es.append(a['new_electrode'])
 qnew=unpack(t['new_target']);mass=exact_sum(qnew);need(set(np.flatnonzero(qnew))==set(es) and mass*Q==t['new_current_units']<=t['old_current_units']==unpair(oldb.mass)*Q and t['new_full_pending_units']==ob['old_pending_units']-t['old_current_units']+t['new_current_units']<=ob['old_pending_units']<=ob['remaining_global_units'],'exact no growth full nominal/global budget with current typed target');sh=np.zeros_like(qnew);sh[es]=qnew[es][::-1];bb=Batch(oldb.positions,tuple(br),tuple(es),pack(qnew),pack(sh),pair(mass),not np.array_equal(qnew,sh));batches=tuple((bb,) if zz==z else () for zz in range(4));ee=list(pp.electrodes);gg=list(pp.gains);pins=list(pp.map_pins);ee[z]=c.electrodes;gg[z]=c.gains;pins[z]=c.map_sha;cs=list(cc);cs[z]=c
 # Ephemeral plan does NOT purport to represent whole residual. Old suffix
 # proof and typed candidate jointly account every remaining factual dose.
 zx=np.zeros((4,128),dtype=q.packet.h().dtype)
 for k in oldb.positions:zx[z,k]=q.packet.h()[pos[z,k]]
 pn=_plan(pp,g_sha=digest(['Y623_typed_current_only',pp.g_sha,t['sha']]),zone_sha=pack(zx)['sha'],batches=batches,electrodes=tuple(ee),gains=tuple(gg),map_pins=tuple(pins),nominal=pair(mass),budget=pair(unpair(l.budget)-unpair(l.spent)));ns=start(pn,l.next_tick-1);proof=stamp(dict(status='explicit_typed_one_current_ephemeral_only',typed_map_sha=t['sha'],observation_sha=ob['sha'],original_plan_sha=pp.identity,original_state_chain=st.chain,original_suffix_sha=ob['old_suffix']['sha'],typed_plan_sha=pn.identity,typed_scope=ob['scope'],expected_base_sha=t['actual_base_sha'],expected_target_sha=t['new_target']['sha'],ledger_seal=l.seal,old_measured_sha=l.measured['sha'],old_seen_sha=l.seen['sha'],requested_facts_sha=ob['requested_facts_sha'],requested_coordinates=ob['requested_coordinates'],old_full_pending_units=ob['old_pending_units'],new_full_pending_units=t['new_full_pending_units'],old_current_units=t['old_current_units'],new_current_units=t['new_current_units'],remaining_global_units=ob['remaining_global_units'],physical_authority=False,existing_standard_suffix_authority=False));return dict(typed=t,plan=pn,state=ns,codecs=tuple(cs),proof=proof),ob

def append(q,m,l,trees,pp,st,cc,mp,typed_bundle,ob,actual,scope,original_stock,cur,safe,route,trees_raw):
 """Actual qualified typed-only numeric custody, then new ordinary residual
 plan copied from unconsumed standard batches. No fake standard transition.
 Independent actual raw parity/replay and full owner guard are external.
 """
 # Re-observe the original actual numeric-refusal and rederive every
 # typed candidate/plan/codec/proof, not a trusted re-sealed caller object.
 expected,again=prepare(q,m,l,trees,pp,st,cc,mp,cur,safe,route,original_stock,trees_raw,receipt=ob);need(expected is not None and eq(again,ob) and typed_bundle['plan']==expected['plan'] and typed_bundle['state']==expected['state'] and typed_bundle['codecs']==expected['codecs'] and eq(typed_bundle['typed'],expected['typed']) and eq(typed_bundle['proof'],expected['proof']),'exact independently rederived typed one-current material; no resealed candidate authority')
 body(ob);b=typed_bundle;t=b['typed'];p=b['plan'];s=b['state'];codes=b['codecs'];proof=b['proof'];body(t);body(proof);z=t['scope']['zone'];old_suffix=suffix(q,m,l,trees,pp,st,cc,mp);need(eq(old_suffix,ob['old_suffix']) and proof['original_suffix_sha']==old_suffix['sha'] and proof['original_plan_sha']==pp.identity and proof['original_state_chain']==st.chain and proof['observation_sha']==ob['sha'] and proof['typed_map_sha']==t['sha'] and eq(t,ob['search']['candidate']) and proof['typed_plan_sha']==p.identity and proof['ledger_seal']==l.seal and proof['old_measured_sha']==l.measured['sha'] and proof['old_seen_sha']==l.seen['sha'],'exact immutable observed original suffix/typed candidate/old custody');need(type(codes[z]) is TypedBatchCodec and eq(codes[z].typed,t) and codes[z].old_codec==cc[z] and all(codes[j]==cc[j] for j in range(4) if j!=z),'only current temporary typed codec no peer or standard codec edits')
 codes[z].verify(trees[z]);r=actual['receipt'];d=r['decision'];ts=t['scope'];need(scope==dict(owner_sha=ts['owner_sha'],root_sha=ts['root_sha'],tick=l.next_tick,action_sha=d['sha']) and d['tick']==l.next_tick==s.next_tick and d['mode']=='correct' and tuple(d['subset'])==(z,) and tuple(r['frame']['active'])==tuple(ts['actual_current_route']) and tuple(d['safe'])==tuple(ts['current_safe']) and d['targets'][z]['sha']==proof['expected_target_sha'],'actual typed same owner/root/action/tick/current route/safety/target');br=actual['branch_rows'][z];de=r['deliveries'][z];need(br['typed_current_map_sha']==t['sha'] and br['typed_base_exact'] is True and br['raw_input']['sha']==proof['expected_base_sha']==de['base']['sha'] and de['status']=='exact' and eq(de['realized'],t['new_target']) and r['qualified'][z] and all(not x for j,x in enumerate(r['qualified']) if j!=z),'actual exact typed base/delivery/own event and measured branch qualifier');ns,rr=transition(p,s,d,r['deliveries'],r['frame'],r['readback']);need(eq(rr,r) and unpair(ns.spent)*Q==t['new_current_units'] and ns.next_tick==l.next_tick+1,'exact independently actual represented typed current dose and physical clock');v0,s0=validate(q,m,l);h=q.packet.h();v=v0.copy();seen=s0.copy();pending=(h>0)&~s0;pos=_position_map(mp);oldb=pp.batches[z][st.cursor[z]];requested={pos[z,k] for k in oldb.positions};need(requested=={tuple(x['fact']) for x in t['entries']} and digest(sorted(requested))==proof['requested_facts_sha'] and len(requested)==proof['requested_coordinates'],'exact original requested literal whole-facet coordinates')
 for x in t['entries']:
  i,j=x['fact'];kb=codes[z].actual_branches.index(x['new_branch']);need(not seen[i,j] and pending[i,j] and codes[z].electrodes[kb]==x['new_electrode'],'actual literal new measured branch assignment');v[i,j]=r['readback'][z][kb]/l.scale;seen[i,j]=True
 spent=unpair(l.spent)+unpair(ns.spent);need(spent<=unpair(l.budget),'actual immutable global branch dose');eid=digest([l.chain,p.identity,t['sha'],proof['sha'],scope,r['chain'],'Y623_typed_actual']);out=replace(l,next_tick=ns.next_tick,spent=pair(spent),measured=pack(v),seen=pack(seen),epoch_ids=(*l.epoch_ids,eid),chain=digest([l.chain,eid]),seal='');out=replace(out,seal=_seal(out));validate(q,m,out);need(v[s0].tobytes()==v0[s0].tobytes() and np.all(seen[s0]) and q.validate(m).h_sha==l.h_sha and out.budget==l.budget and out.start_tick==l.start_tick and out.max_ticks==l.max_ticks,'actual immutable previous bytes/h/budget/absolute horizon')
 # Fresh ordinary epoch, copying original unconsumed batch bytes verbatim
 # (except exactly the selected now-measured batch). Old state never
 # receives a fabricated transition on standard old electrodes.
 pending2=(h>0)&~seen;rest=tuple(tuple(rows[j+(1 if zz==z else 0):]) for zz,(rows,j) in enumerate(zip(pp.batches,st.cursor,strict=True)));rem=sum((unpair(bb.mass) for row in rest for bb in row),F(0));need(rem*Q==proof['old_full_pending_units']-proof['old_current_units'] and rem<=unpair(out.budget)-unpair(out.spent),'unchanged standard residual batch nominal, no budget replenishment');fields={(zz,k):pos[zz,k] for zz,bs in enumerate(rest) for bb in bs for k in bb.positions};need(set(fields.values())==set(zip(*np.nonzero(pending2))) and len(fields)==int(pending2.sum())==sum(len(bb.positions) for row in rest for bb in row),'every remaining original pending factual coordinate exactly once');continuation=None;status='complete_original_field' if not np.any(pending2) else 'global_absolute_horizon_refusal' if out.next_tick>out.start_tick+out.max_ticks else 'standard_residual_epoch_ready'
 if status=='standard_residual_epoch_ready':
  x=np.zeros((4,128),dtype=h.dtype)
  for i,(zz,j) in enumerate(zip(mp['facet_zone'],mp['facet_offset'],strict=True)):x[zz,j:j+4]=np.where(pending2[i],h[i],0)
  pn=_plan(pp,g_sha=digest(['Y623_standard_residual_epoch',pp.g_sha,old_suffix['mapping_sha'],pack(pending2)['sha']]),zone_sha=pack(x)['sha'],batches=rest,nominal=pair(rem),budget=pair(unpair(out.budget)-unpair(out.spent)));sn=start(pn,out.next_tick-1);ordinary=suffix(q,m,out,trees,pn,sn,cc,mp);need(pn.map_pins==pp.map_pins and pn.electrodes==pp.electrodes and pn.gains==pp.gains and ordinary['pending_count']==int(pending2.sum()),'independent ordinary standard residual full suffix with unchanged codecs and future batch bytes');continuation=dict(plan=pn,state=sn,codecs=cc,mapping=mp,suffix=ordinary)
 rec=stamp(dict(status=status,typed_plan_sha=p.identity,original_standard_plan_sha=pp.identity,pre_ledger_seal=l.seal,post_ledger_seal=out.seal,actual_raw_sha=digest(actual),actual_new_count=len(requested),actual_new_facts_sha=digest(sorted(requested)),actual_old_prefix_bitwise=True,actual_spent=ns.spent,global_spent=out.spent,remaining_standard_nominal=pair(rem),remaining_global=pair(unpair(out.budget)-unpair(out.spent)),remaining_standard_batch_sha=digest([[asdict(bb) for bb in row] for row in rest]),standard_residual_plan_sha=continuation['plan'].identity if continuation else None,old_standard_state_unchanged=True,physical_authority=False,max_observed_error=float(np.max(abs(v[seen]-h[seen])))));return out,continuation,rec
