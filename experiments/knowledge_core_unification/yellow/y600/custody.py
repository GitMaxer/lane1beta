"""Per-current whole-facet suffix authority for multiple detached geometry epochs.
Native physical provenance, current raw preview/commit and complete owner rollback
are external required checks; this module neither executes nor authorizes them.
"""
from dataclasses import replace
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import validate,_seal
from experiments.knowledge_core_unification.yellow.y557.plan import verify,check_state,propose,transition
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack,unpack,pair,unpair
from experiments.knowledge_core_unification.yellow.y564.frontier import represented_units,Q
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y590.frontier import need,stamp,body,reference_action,canonical_sig,sig_coords

def suffix(q,m,l,trees,plan,state,codecs,mapping):
 """Verify every residual ledger coordinate is represented exactly once in
 the current plan's unconsumed suffix, with no reset of dose/time. This is
 stronger than verifying only current requested batches. State history is
 independently replayed by caller; this is not a trusted serialized cursor.
 """
 v,seen=validate(q,m,l);packet=q.validate(m);h=packet.h();pending=(h>0)&~seen
 verify(plan);check_state(plan,state)
 need(len(trees)==len(codecs)==len(plan.batches)==4 and plan.active_cap==2 and plan.source_pin==l.source_pin and plan.h_sha==l.h_sha and plan.scale==l.scale and state.next_tick==l.next_tick and l.next_tick<=l.start_tick+l.max_ticks,'same actual source/clock/scale/current plan')
 need(unpair(plan.budget)-unpair(state.spent)==unpair(l.budget)-unpair(l.spent),'epoch remaining represented budget equals immutable global remaining')
 zones=tuple(mapping['facet_zone']);offs=tuple(mapping['facet_offset']);need(len(zones)==len(offs)==64 and len(set(zip(zones,offs)))==64 and all(type(z) is int and 0<=z<4 and type(j) is int and j%4==0 and 0<=j<=124 for z,j in zip(zones,offs)),'complete unique source-independent whole facet logical map')
 pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(zones,offs,strict=True)) for k in range(4)};covered=set();all_positions=set();nominal=F(0);count=[]
 for z,bs in enumerate(plan.batches):
  codec=codecs[z]
  if codec is None:need(not bs and plan.map_pins[z] is None,'no unsupported actual physical codec');count.append(0);continue
  codec.verify(trees[z]);need(codec.tree_sha==BranchCodec.pin(trees[z]) and codec.map_sha==plan.map_pins[z] and tuple(codec.electrodes)==tuple(plan.electrodes[z]) and tuple(codec.gains)==tuple(plan.gains[z]),'exact actual branch map, electrode, gain pins')
  count.append(len(bs)-state.cursor[z]);
  for b in bs[:state.cursor[z]]:
   # Already consumed batches may only refer to facts that were observed
   # in this or older ledger epochs; no fabricated cursor skipping pending.
   need(all(seen[pos[z,k]] for k in b.positions),'consumed cursor never skips pending source support')
  for b in bs[state.cursor[z]:]:
   raw=unpack(b.correct);fs={}
   for k,kb,e in zip(b.positions,b.branches,b.electrodes,strict=True):
    i,j=pos[z,k];need(pending[i,j] and (i,j) not in covered and (z,k) not in all_positions and plan.electrodes[z][kb]==e,'unseen unique factual coordinate with actual electrode')
    units=represented_units([h[i,j]],[plan.gains[z][kb]],l.scale);need(units is not None and F(float(raw[e]))*Q==units[0],'exact native-gain represented original coordinate dose')
    covered.add((i,j));all_positions.add((z,k));fs.setdefault(i,set()).add(j)
   need(all(ks==set(np.flatnonzero(pending[i])) for i,ks in fs.items()),'no partial original whole-facet split');nominal+=unpair(b.mass)
 need(covered==set(zip(*np.nonzero(pending))) and nominal<=unpair(l.budget)-unpair(l.spent),'all and only original pending coordinates once; actual remaining branch feasibility')
 return stamp(dict(status='current_full_suffix_detached_only',source_pin=l.source_pin,h_sha=l.h_sha,source_payload_sha=packet.h_sha,ledger_seal=l.seal,ledger_chain=l.chain,measured_sha=l.measured['sha'],seen_sha=l.seen['sha'],plan_sha=plan.identity,state_chain=state.chain,state_cursor=list(state.cursor),state_index=state.index,tick=l.next_tick,remaining_budget=pair(unpair(l.budget)-unpair(l.spent)),remaining_nominal=pair(nominal),remaining_ticks=l.start_tick+l.max_ticks-l.next_tick+1,tree_pins=[BranchCodec.pin(t) for t in trees],mapping_sha=digest([zones,offs]),pending_count=len(covered),pending_sha=digest(sorted(covered)),demand=count,physical_authority=False))

def advance(q,m,l,trees,plan,state,codecs,mapping,record,scope,owner_sha,root_sha,route,safe,proof):
 """Append one actual witnessed correct action or no-drive. The caller must
 independently audit exact native raw parity/branch inverse/local/Mesh.
 Partial failed actual action still spends all represented branch dose; the
 returned ledger cannot silently grant missing support. A subsequent suffix
 with a partially failed batch remains possible only if budget remains.
 """
 bound=suffix(q,m,l,trees,plan,state,codecs,mapping);body(proof);need(digest(bound)==digest(proof),'exact current suffix witness rederived; no stale/resealed grant')
 d=record['decision'];ss=tuple(d['subset']);need(d['mode']=='correct' and d['tick']==l.next_tick and tuple(d['safe'])==tuple(safe) and tuple(record['frame']['active'])==tuple(route) and scope==dict(owner_sha=owner_sha,root_sha=root_sha,tick=l.next_tick,action_sha=d['sha']),'actual current original owner/root/action/tick route only')
 need(digest(propose(plan,state,tuple(safe),ss,'correct'))==digest(d),'exact actual decision')
 ref=reference_action(q,m,l,trees,tuple(safe),tuple(route),plan,state,mapping['facet_zone'],mapping['facet_offset'],codecs,ss,owner_sha,root_sha) if ss else None
 ns,r=transition(plan,state,d,record['deliveries'],record['frame'],record['readback']);need(digest(r)==digest(record),'exact actual transition replay')
 v0,s0=validate(q,m,l);v=v0.copy();seen=s0.copy();h=q.validate(m).h();pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(mapping['facet_zone'],mapping['facet_offset'],strict=True)) for k in range(4)}
 added=set()
 for z,j in enumerate(d['batches']):
  if j is None or not r['qualified'][z]:continue
  b=plan.batches[z][j]
  for k,kb in zip(b.positions,b.branches,strict=True):
   i,jj=pos[z,k];need(not seen[i,jj] and h[i,jj]>0,'never rewrite or synthesize original factual support');seen[i,jj]=True;v[i,jj]=r['readback'][z][kb]/l.scale;added.add((i,jj))
 if ref is None:need(not added and unpair(ns.spent)==unpair(state.spent),'actual no-drive has no factual/dose change')
 else:need(added<=sig_coords(canonical_sig(ref['reference_signature'])),'only actual requested whole-facet support')
 delta=unpair(ns.spent)-unpair(state.spent);spent=unpair(l.spent)+delta;need(delta>=0 and spent<=unpair(l.budget),'all actual represented attempted dose globally charged, no refund')
 eid=digest([l.chain,plan.identity,state.chain,bound['sha'],scope,d['sha'],'Y600_current']);out=replace(l,next_tick=ns.next_tick,spent=pair(spent),measured=pack(v),seen=pack(seen),epoch_ids=(*l.epoch_ids,eid),chain=digest([l.chain,eid,r['chain']]),seal='');out=replace(out,seal=_seal(out));validate(q,m,out);need(v[s0].tobytes()==v0[s0].tobytes() and np.all(seen[s0]) and q.validate(m).h_sha==l.h_sha and out.budget==l.budget and out.start_tick==l.start_tick and out.max_ticks==l.max_ticks and out.next_tick==l.next_tick+1,'immutable measured prefix/h/global physical time and dose')
 return out,ns,stamp(dict(status='actual_numeric_custody_only',pre_suffix_sha=bound['sha'],pre_ledger_seal=l.seal,post_ledger_seal=out.seal,actual_scope=scope,actual_receipt_sha=digest(r),actual_added_count=len(added),actual_added_sha=digest(sorted(added)),actual_spent=pair(delta),global_spent=out.spent,remaining_budget=pair(unpair(out.budget)-unpair(out.spent)),full_requested=bool(ref is not None and added==sig_coords(canonical_sig(ref['reference_signature']))),physical_authority=False))
