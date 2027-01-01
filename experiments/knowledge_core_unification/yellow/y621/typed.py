"""Explicit detached one-current positive-afferent permutation map. It is
NOT SparseCodec, its old strongest-fit verifier never accepts new electrodes.
A separate experimental actual executor/physical receipt is required.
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
from experiments.knowledge_core_unification.yellow.y619.mapping import positive_entries,solve,Q
from .lock import channels

@dataclass(frozen=True)
class TypedCurrentCodec:
 positions:tuple;actual_branches:tuple;electrodes:tuple;gains:tuple;width:int;physical_k:int;k:int;tree_sha:str;map_sha:str;old_codec:SparseCodec;typed:dict
 def verify(self,tree):
  old=self.old_codec;need(type(old) is SparseCodec,'original strongest SparseCodec unchanged');old.verify(tree);body(self.typed);need(self.typed['kind']=='explicit_new_typed_current_positive_afferent_map_only' and self.typed['mode']=='permute_same_branch_set' and self.typed['physical_authority'] is False and self.typed['existing_SparseCodec_authority'] is False and self.tree_sha==old.tree_sha==BranchCodec.pin(tree)==self.typed['tree_sha'],'explicit separate typed current tree and old authority scope');entries=positive_entries(tree);ee=list(old.electrodes);gg=list(old.gains);used=set()
  for z in self.typed['entries']:
   b=z['new_branch'];e=z['new_electrode'];g=F(*z['new_gain_exact']);need(b not in used and b in old.actual_branches and any(ee0==e and g0==g for ee0,g0 in entries[b]),'actual same masked positive branch/electrode/gain membership');k=old.actual_branches.index(b);ee[k]=e;gg[k]=float(g);used.add(b)
  need(len(used)==4 and used=={r['original_branch'] for r in self.typed['entries']} and self.positions==old.positions and self.actual_branches==old.actual_branches and self.electrodes==tuple(ee) and self.gains==tuple(gg) and self.width==old.width and self.physical_k==old.physical_k and self.k==old.k and self.map_sha==digest(['Y621_EXPLICIT_TYPED_CURRENT_ONLY',old.map_sha,self.typed['sha'],list(ee),list(gg)]),'exact full explicit new current map, unused physical branches unchanged');return True

def make_codec(tree,old,typed):
 old.verify(tree);body(typed);ee=list(old.electrodes);gg=list(old.gains)
 for r in typed['entries']:
  k=old.actual_branches.index(r['new_branch']);ee[k]=r['new_electrode'];gg[k]=float(F(*r['new_gain_exact']))
 c=TypedCurrentCodec(old.positions,old.actual_branches,tuple(ee),tuple(gg),old.width,old.physical_k,old.k,old.tree_sha,digest(['Y621_EXPLICIT_TYPED_CURRENT_ONLY',old.map_sha,typed['sha'],ee,gg]),old,typed);c.verify(tree);return c

def build_typed(q,m,l,trees,pp,st,cc,mp,cur,safe,route,actual_old_stock,typed):
 """Independent exact candidate recomputation from actual OLD numeric
 refusal's same-current base, no reuse of prior strongest map authority.
 Only this last pending whole facet, same nominal mass and branch set.
 """
 body(typed);z=1;old_raw=actual_old_stock['raw'];old_r=old_raw['receipt'];de=old_r['deliveries'][z];old_target=old_r['decision']['targets'][z];old_bound=suffix(q,m,l,trees,pp,st,cc,mp);scope=typed['scope'];need(actual_old_stock['sha']==digest(old_raw)==scope['original_stock_probe_sha'] and actual_old_stock['scope']['owner_sha']==cur['owner_sha']==scope['owner_sha'] and actual_old_stock['scope']['root_sha']==cur['root_sha']==scope['root_sha'] and scope['tick']==l.next_tick==st.next_tick and scope['old_plan_sha']==pp.identity and scope['original_ledger_seal']==l.seal and scope['source_pin']==l.source_pin and scope['h_sha']==l.h_sha and scope['actual_base_sha']==de['base']['sha']==old_raw['branch_rows'][z]['raw_input']['sha'] and scope['old_target_sha']==old_target['sha'] and scope['current_safe']==list(safe) and scope['actual_current_route']==list(route) and tuple(old_r['frame']['active'])==tuple(route) and de['status']=='numeric_refusal' and F(*de['mass'])==0 and np.count_nonzero(unpack(de['realized']))==0,'actual current original numeric-refused zero delivery and exact same owner/root/base/old source/plan/ledger pins');need(actual_old_stock['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True),'exact full stock-probe current root rollback')
 ch=channels(q,pp,mp,cc[z],old_target);full=int(F(*pp.nominal)*Q);remain=int(F(*old_bound['remaining_budget'])*Q);r=solve(trees[z],unpack(de['base']),unpack(old_target),ch,scope,pp.scale,pp.branch_tol,full,remain,'permute_same_branch_set');need(r['exact_identical_total_feasible'] is True and r['nominal_candidate'] is not None and digest(r['nominal_candidate'])==digest(typed),'independent exact same-root typed map from exhaustive actual positive afferent/permutation proof')
 newc=make_codec(trees[z],cc[z],typed);need(sum(len(b) for b in pp.batches)==1 and len(pp.batches[z])==1 and st.cursor[z]==0 and old_bound['pending_count']==4 and st.index==0,'only explicit last original pending complete facet, no future-plan mutation');oldb=pp.batches[z][0];pos={(zz,j+k):(i,k) for i,(zz,j) in enumerate(zip(mp['facet_zone'],mp['facet_offset'],strict=True)) for k in range(4)};byfact={tuple(r['fact']):r for r in typed['entries']};need(set(byfact)=={pos[z,k] for k in oldb.positions}=={(62,j) for j in range(4)},'same exact literal four original factual coordinates and old logical positions');br=[];es=[]
 for pp0 in oldb.positions:
  e=byfact[pos[z,pp0]];kb=newc.actual_branches.index(e['new_branch']);need(newc.electrodes[kb]==e['new_electrode'] and F(float(newc.gains[kb]))==F(*e['new_gain_exact']),'exact typed new factual branch and electrode');br.append(kb);es.append(e['new_electrode'])
 qnew=unpack(typed['new_target']);need(set(np.flatnonzero(qnew))==set(es) and exact_sum(qnew)==F(*oldb.mass)==F(typed['new_current_units'],Q)==F(typed['old_current_units'],Q),'exact equal NOMINAL original total (old actual was zero)');sh=np.zeros_like(qnew);sh[es]=qnew[es][::-1];bb=Batch(oldb.positions,tuple(br),tuple(es),pack(qnew),pack(sh),oldb.mass,not np.array_equal(qnew,sh));batches=list(pp.batches);batches[z]=(bb,);elect=list(pp.electrodes);gain=list(pp.gains);pins=list(pp.map_pins);elect[z]=newc.electrodes;gain[z]=newc.gains;pins[z]=newc.map_sha
 pn=replace(pp,g_sha=digest(['Y621_experimental_explicit_type',pp.g_sha,typed['sha']]),batches=tuple(batches),electrodes=tuple(elect),gains=tuple(gain),map_pins=tuple(pins),identity='');pn=replace(pn,identity=digest(material(pn)));verify(pn);need(pn.source_pin==l.source_pin and pn.h_sha==l.h_sha and pn.scale==l.scale and pn.nominal==pp.nominal and pn.budget==pp.budget and unpair(pn.budget)==unpair(l.budget)-unpair(l.spent),'same immutable global budget/scale/h/nominal, distinct explicit typed plan')
 codes=list(cc);codes[z]=newc;ns=start(pn,l.next_tick-1);proof=stamp(dict(status='explicit_typed_current_only_no_physical_authority',typed_map_sha=typed['sha'],original_plan_sha=pp.identity,typed_plan_sha=pn.identity,original_suffix_sha=old_bound['sha'],ledger_seal=l.seal,old_measured_sha=l.measured['sha'],old_seen_sha=l.seen['sha'],expected_base_sha=typed['actual_base_sha'],expected_target_sha=typed['new_target']['sha'],typed_scope=scope,requested_facts_sha=digest(sorted(byfact)),physical_authority=False));return pn,ns,tuple(codes),proof

def append_typed(q,m,l,typed,p,s,codes,proof,actual,scope):
 """Separate explicit actual typed current numeric custody. Never invoke
 standard Y600/SparseCodec authority for altered quantization/map.
 Actual raw physical readback, event and preview/commit audited externally.
 """
 body(typed);body(proof);z=1;need(type(codes[z]) is TypedCurrentCodec and digest(codes[z].typed)==digest(typed) and proof['ledger_seal']==l.seal and proof['old_measured_sha']==l.measured['sha'] and proof['old_seen_sha']==l.seen['sha'] and proof['typed_plan_sha']==p.identity and proof['typed_map_sha']==typed['sha'],'same explicit typed current measured prefix and plan proof');d=actual['receipt']['decision'];r=actual['receipt'];scope0=typed['scope'];need(scope==dict(owner_sha=scope0['owner_sha'],root_sha=scope0['root_sha'],tick=l.next_tick,action_sha=d['sha']) and d['tick']==l.next_tick==s.next_tick and d['mode']=='correct' and tuple(d['subset'])==(z,) and tuple(r['frame']['active'])==tuple(scope0['actual_current_route']) and tuple(d['safe'])==tuple(scope0['current_safe']) and d['targets'][z]['sha']==proof['expected_target_sha'],'actual typed same owner/root/action/tick/current route/safety/target');br=actual['branch_rows'][z];de=r['deliveries'][z];need(br['typed_current_map_sha']==typed['sha'] and br['typed_base_exact'] is True and br['raw_input']['sha']==proof['expected_base_sha']==de['base']['sha'] and de['status']=='exact' and eq(de['realized'],typed['new_target']) and r['qualified'][z] and all(not x for i,x in enumerate(r['qualified']) if i!=z),'actual exact separate typed native base/delivery/own event and branch qualifier')
 ns,actual0=transition(p,s,d,r['deliveries'],r['frame'],r['readback']);need(digest(actual0)==digest(r) and F(*ns.spent)*Q==typed['new_current_units'] and ns.next_tick==l.next_tick+1,'exact actual typed transition and represented dose');v0,s0=validate(q,m,l);v=v0.copy();seen=s0.copy();pending=(q.packet.h()>0)&~s0;need(set(zip(*np.nonzero(pending)))=={tuple(x['fact']) for x in typed['entries']},'typed requested exact all remaining original whole facet no new facts invented')
 for x in typed['entries']:
  i,j=x['fact'];kb=codes[z].actual_branches.index(x['new_branch']);need(not seen[i,j] and pending[i,j] and codes[z].electrodes[kb]==x['new_electrode'],'actual literal new measured branch assignment');v[i,j]=r['readback'][z][kb]/l.scale;seen[i,j]=True
 spent=unpair(l.spent)+unpair(ns.spent);need(spent<=unpair(l.budget),'actual immutable global branch dose');eid=digest([l.chain,p.identity,typed['sha'],proof['sha'],scope,r['chain']]);out=replace(l,next_tick=ns.next_tick,spent=pair(spent),measured=pack(v),seen=pack(seen),epoch_ids=(*l.epoch_ids,eid),chain=digest([l.chain,eid]),seal='');out=replace(out,seal=_seal(out));validate(q,m,out);need(v[s0].tobytes()==v0[s0].tobytes() and np.all(seen[s0]) and np.array_equal(seen,q.packet.h()>0) and q.validate(m).h_sha==l.h_sha and out.budget==l.budget and out.start_tick==l.start_tick and out.max_ticks==l.max_ticks,'actual measured full field and previous bytes/h/global budget/clock immutable');return out,stamp(dict(status='actual_typed_numeric_custody_only',pre_ledger_seal=l.seal,post_ledger_seal=out.seal,actual_raw_sha=digest(actual),actual_new_count=4,actual_old_prefix_bitwise=True,actual_spent=ns.spent,global_spent=out.spent,max_error=float(np.max(abs(v-q.packet.h()))),physical_authority=False))

def eq(a,b):return digest(a)==digest(b)
