"""Independent structural Y557 plan and separate detached custody proof.
No existing baseline/emergency epoch append permission or native authority."""
from dataclasses import replace,asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import validate,replay,Ledger,_seal
from experiments.knowledge_core_unification.yellow.y557.plan import Plan,material,verify,start,propose,transition
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import SparseCodec
from experiments.knowledge_core_unification.yellow.y485.online import pack,unpack,digest,pair,unpair,exact_sum,Batch
from experiments.knowledge_core_unification.yellow.y564.frontier import represented_units,Q
from .frontier import need,body,reference_action,solve_current,canonical_sig,sig_coords
def verified_region(q,m,l,trees,safe,route,plan,state,facet_zone,facet_offset,codecs,selected,owner_sha,root_sha,witness):
 body(witness);expected=solve_current(q,m,l,trees,safe,route,plan,state,facet_zone,facet_offset,codecs,selected,owner_sha,root_sha,work_cap=witness['result']['work_cap'],explicit=True)
 need(digest(expected)==digest(witness) and witness['result']['complete'],'exact complete explicit same-facts region replay')
 return expected
def _build_verified(q,m,l,trees,witness,candidate_sha,*,branch_tol=2e-5):
 """Private builder AFTER deterministic region proof independently
 replayed. Public detached_plan performs that replay itself."""
 r=witness['result'];need(r['complete'] and 0<branch_tol<=1e-4,'complete bounded region only')
 found=[c for q0 in r['region'] for c in q0['feasible_frontier'] if c['sha']==candidate_sha];need(len(found)==1,'unique feasible explicit current geometry candidate');c=found[0];body(c)
 _,seen=validate(q,m,l);packet=q.validate(m);h=packet.h();pending=(h>0)&~seen;n=len(trees);x=np.zeros((n,r['cells']),dtype=h.dtype)
 need(witness['scope']['ledger_seal']==l.seal and witness['scope']['h_sha']==packet.h_sha and r['scale']==l.scale and F(*r['remaining_budget'])==unpair(l.budget)-unpair(l.spent),'actual immutable source ledger/scale/global remaining')
 for i,(z,j) in enumerate(zip(c['facet_zone'],c['facet_offset'],strict=True)):x[z,j:j+4]=np.where(pending[i],h[i],0)
 pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(c['facet_zone'],c['facet_offset'],strict=True)) for k in range(4)}
 cc=[];batches=[];electrodes=[];gains=[];width=[];pins=[];covered=set()
 for z,t in enumerate(trees):
  positions=tuple(j+k for i,(owner,j) in enumerate(zip(c['facet_zone'],c['facet_offset'],strict=True)) if owner==z for k in range(4));K=len(r['tree_entries'][z]);bins=c['bins'][z]
  if K<3 or not positions:
   need(not bins,'missing actual positive codec');cc.append(None);electrodes.append(());gains.append(());width.append(int(t.d));pins.append(None);batches.append(());continue
  codec=SparseCodec.fit(t,positions,K);cc.append(codec);codec.verify(t);need(codec.tree_sha==witness['scope']['tree_pins'][z],'immutable actual native branch tree pin')
  e=codec.electrodes;gg=codec.gains;electrodes.append(e);gains.append(gg);width.append(codec.width);pins.append(codec.map_sha);order=tuple(sorted(range(K),key=lambda j:(-gg[j],j)));bb=[]
  for ids0 in bins:
   ids=tuple(ids0);pp=tuple(sorted(c['facet_offset'][i]+j for i in ids for j in range(4) if pending[i,j]));branches=order[:len(pp)];u=represented_units([x[z,i] for i in pp],[gg[j] for j in branches],l.scale);need(u is not None,'exact represented candidate bin')
   qv=np.zeros(codec.width,dtype='f4');assigned=tuple(e[j] for j in branches);qv[list(assigned)]=np.asarray(u,dtype='f4')/np.float32(Q);sh=np.zeros_like(qv);sh[list(assigned)]=qv[list(assigned)][::-1]
   facts={pos[z,i] for i in pp};need(not covered.intersection(facts) and all(pending[i,j] for i,j in facts),'no repeated measured or pending coordinate')
   for i in ids:need({j for ii,j in facts if ii==i}==set(np.flatnonzero(pending[i])),'whole original facet in each candidate batch')
   covered.update(facts);bb.append(Batch(pp,branches,assigned,pack(qv),pack(sh),pair(exact_sum(qv)),not np.array_equal(qv,sh)))
  batches.append(tuple(bb))
 need(covered==set(zip(*np.nonzero(pending))),'exact complete residual original factual coordinates')
 nom=sum((unpair(b.mass) for zz in batches for b in zz),F(0));need(nom*Q==c['mass_units'] and nom<=unpair(l.budget)-unpair(l.spent) and c['forced_lower_ticks']<=l.start_tick+l.max_ticks-l.next_tick+1,'exact residual nominal mass/absolute horizon')
 gsha=digest(['Y590_explicit_current_geometry',r['pending_support_sha'],c['facet_zone'],c['facet_offset'],c['bins'],c['requested'],c['sha']])
 data=dict(source_pin=packet.source_pin,h_sha=packet.h_sha,g_sha=gsha,zone_sha=pack(x)['sha'],map_pins=tuple(pins),electrodes=tuple(electrodes),gains=tuple(gains),width=tuple(width),batches=tuple(batches),scale=l.scale,nominal=pair(nom),budget=pair(unpair(l.budget)-unpair(l.spent)),active_cap=r['active_cap'],max_ticks=64,branch_tol=float(branch_tol))
 p=Plan(**data,identity='');p=replace(p,identity=digest(material(p)));need(verify(p),'independent structural Y557 plan')
 s=start(p,l.next_tick-1);ss=tuple(c['current_subset']);ref=reference_action(q,m,l,trees,r['safe'],r['route'],p,s,c['facet_zone'],c['facet_offset'],cc,ss,witness['scope']['owner_sha'],witness['scope']['root_sha'])
 need(canonical_sig(ref['reference_signature'])==canonical_sig(c['current_signature']) and tuple(ref['requested'])==tuple(r['requested']) and ref['reference_mass_units']==c['current_mass_units'],'structural plan exact current factual physical signature')
 out=dict(status='detached_same_facts_plan_only',physical_authority=False,existing_y562_append_permission=False,existing_y585_append_permission=False,codecs=tuple(cc),plan=p,subset=ss,candidate_sha=candidate_sha,witness_sha=witness['sha'],ledger_seal=l.seal,tree_pins=tuple(witness['scope']['tree_pins']),owner_sha=witness['scope']['owner_sha'],root_sha=witness['scope']['root_sha'],route=tuple(r['route']),safe=tuple(r['safe']),next_tick=l.next_tick,remaining_ticks=l.start_tick+l.max_ticks-l.next_tick+1,mapping=dict(facet_zone=c['facet_zone'],facet_offset=c['facet_offset']),requested=tuple(r['requested']),signature=c['current_signature'],target_sha=pack(x)['sha']);out['sha']=built_pin(out);return out
def built_pin(built):
 v={k:x for k,x in built.items() if k not in ('sha','plan','codecs')};v['plan']=asdict(built['plan']);v['codecs']=[asdict(c) if c else None for c in built['codecs']];return digest(v)
def detached_plan(q,m,l,trees,safe,route,plan,state,facet_zone,facet_offset,codecs,selected,owner_sha,root_sha,witness,candidate_sha):
 expected=verified_region(q,m,l,trees,safe,route,plan,state,facet_zone,facet_offset,codecs,selected,owner_sha,root_sha,witness)
 return _build_verified(q,m,l,trees,expected,candidate_sha)
def append_current(q,m,l,built,record,actual_scope):
 """Detached numeric custody for one actual attempted correct tick.
 Caller independently replays original prefix and candidate witness and
 authenticates actual same-root native preview/committed parity + tree
 inverse. Even failed actual delivery spends dose; no physical authority.
 Never use hypothetical candidate preview as an actual commit."""
 v0,seen0=validate(q,m,l);packet=q.validate(m);h=packet.h();p=built['plan'];need(built['sha']==built_pin(built) and built['physical_authority'] is False and built['ledger_seal']==l.seal and built['next_tick']==l.next_tick and built['remaining_ticks']==l.start_tick+l.max_ticks-l.next_tick+1>0 and verify(p) and p.source_pin==l.source_pin and p.h_sha==l.h_sha and p.scale==l.scale and unpair(p.budget)==unpair(l.budget)-unpair(l.spent),'same immutable original prefix/clock/scale/global budget')
 d=record['decision'];ss=tuple(built['subset']);need(d['mode']=='correct' and tuple(d['subset'])==ss and d['tick']==l.next_tick and tuple(d['safe'])==tuple(built['safe']) and tuple(record['frame']['active'])==tuple(built['route']) and actual_scope==dict(owner_sha=built['owner_sha'],root_sha=built['root_sha'],tick=l.next_tick,action_sha=d['sha']),'actual current original root/route/safety and intended correct subset')
 s=start(p,l.next_tick-1);ns,r=transition(p,s,d,record['deliveries'],record['frame'],record['readback']);need(digest(r)==digest(record),'exact actual current transition replay')
 zones=built['mapping']['facet_zone'];offs=built['mapping']['facet_offset'];pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(zones,offs,strict=True)) for k in range(4)}
 v=v0.copy();seen=seen0.copy();requested={i for i in built['requested']};delivered=set();pending=(h>0)&~seen0;signature=[]
 for z,j in enumerate(d['batches']):
  if j is None:continue
  b=p.batches[z][j];fs={pos[z,k] for k in b.positions};need(not delivered.intersection(fs) and all(i in requested and pending[i,k] for i,k in fs),'exact same requested unseen original coordinates');delivered.update(fs)
  nominal=unpack(b.correct);codec=built['codecs'][z];sig=[]
  for k,kb,e in zip(b.positions,b.branches,b.electrodes,strict=True):
   i,jj=pos[z,k];u=F(float(nominal[e]))*Q;need(u.denominator==1 and codec.electrodes[kb]==e,'actual immutable nominal electrode mapping');sig.append((i,jj,codec.actual_branches[kb],e,int(u)))
  signature.append((z,sig))
  if not r['qualified'][z]:continue
  for k,kb in zip(b.positions,b.branches,strict=True):
   i,jj=pos[z,k];need(not seen[i,jj],'never rewrite measured prefix');seen[i,jj]=True;v[i,jj]=r['readback'][z][kb]/l.scale
 need(canonical_sig(signature)==canonical_sig(built['signature']) and delivered==sig_coords(canonical_sig(built['signature'])) and delivered=={(i,j) for i in requested for j in range(4) if pending[i,j]},'exact requested original whole-facet current action')
 spent=unpair(l.spent)+unpair(ns.spent);need(spent<=unpair(l.budget),'actual represented global dose even for failed read')
 chain=digest([l.chain,p.identity,r['chain'],s.next_tick]);out=Ledger(l.source_pin,l.h_sha,l.start_tick,ns.next_tick,l.budget,pair(spent),l.max_ticks,l.scale,pack(v),pack(seen),(*l.epoch_ids,digest([p.identity,l.next_tick,l.chain,built['candidate_sha']])),chain)
 out=replace(out,seal=_seal(out));validate(q,m,out)
 need(v[seen0].tobytes()==v0[seen0].tobytes() and q.validate(m).payload==packet.payload,'bitwise original measured prefix and h')
 return out
def append_current_from_original(q,m,tick,budget,scale,epochs,trees,safe,route,plan,state,facet_zone,facet_offset,codecs,selected,owner_sha,root_sha,witness,candidate_sha,record,actual_scope,*,max_ticks=64):
 """Standard original Y562 prefix reconstructed, then a distinct Y590
 proof. Prior Y585 alternates require independently replayed Y585
 custody before lower-level append_current; no old append bypass."""
 l=replay(q,m,tick,budget,scale,epochs,max_ticks)
 d=detached_plan(q,m,l,trees,safe,route,plan,state,facet_zone,facet_offset,codecs,selected,owner_sha,root_sha,witness,candidate_sha)
 return append_current(q,m,l,d,record,actual_scope)
