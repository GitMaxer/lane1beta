"""Lock first archived nonempty-prefix >=3 distinct feasible current physical signatures, no native ticks."""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,transition,propose
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y564.frontier import detached_plan as old_detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y585.audit import audit as audit_y585
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import solve_current,canonical_sig,sig_coords,key,need,stamp
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified
SEED,TICK=28513,31

def first_panel(archive):
 need(archive['sha']==digest({k:v for k,v in archive.items() if k!='sha'}) and archive['additional_ticks']==0,'Y590 sealed detached archive')
 panels=[(o['seed'],p['tick'],o,p) for o in archive['owners'] for p in o['panels'] if p['old_measured_coords']>0 and p['complete_search'] and p['distinct_feasible_signatures']>=2]
 need(panels,'no predeclared multipath nonempty opportunity; prospective cohort only')
 return min(panels,key=lambda z:z[:2])

def lock(raw_path,region_path):
 y=json.loads(region_path.read_text());seed,tick,owner,panel=first_panel(y);need((seed,tick)==(SEED,TICK),'first predeclared multipath panel')
 b=raw_path.read_bytes();doc=json.loads(b);prior=audit_y585(raw_path);need(doc['seed']==seed and doc['status']=='complete' and prior['raw_sha']==owner['raw_sha']==hashlib.sha256(b).hexdigest(),'actual sealed original Y585 raw')
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt)
 g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);need(eq(asdict(p0),doc['plan']) and p0.budget==p0.nominal and q.packet.h_sha==doc['h_sha'],'exact original source/whole budget')
 a=doc['arms']['frontier_remap'];prefix=[r['receipt'] for step in a['prefix']['steps'] for r in step['records']];l0=begin(q,m,doc['rest_clock'][0],p0.budget,p0.scale);l1=append_epoch(q,m,l0,g,p0,prefix);need(eq(asdict(l1),a['prefix']['ledger']),'actual measured prefix')
 safe0=safety(a['root']['chemistry']);oldw=a['witness'];det=old_detached_plan(q,m,l1,tt,safe0,oldw);p,cc=det['plan'],det['codecs'];mp=oldw['result']['selected'];need(eq(asdict(p),a['plan']) and eq(mp['facet_zone'],a['mapping']['facet_zone']) and eq(mp['facet_offset'],a['mapping']['facet_offset']),'immutable original residual geometry')
 s=start(p,l1.next_tick-1);rows=[];row=None
 for r in a['continuation']['records']:
  if r['receipt']['frame']['tick']==tick:row=r;break
  ns,rr=transition(p,s,r['receipt']['decision'],r['receipt']['deliveries'],r['receipt']['frame'],r['receipt']['readback']);need(eq(rr,r['receipt']),'actual pre-panel residual receipt');s=ns;rows.append(rr)
 need(row is not None,'locked panel actual row');l=replay_residual(q,m,l0.start_tick,l0.budget,l0.scale,[(g,p0,prefix)],tt,safe0,oldw,rows) if rows else l1
 safe=safety(row['pre_chemistry']);route=tuple(row['shadow']['raw']['receipt']['frame']['active']);ss=tuple(row['selected']);v=solve_current(q,m,l,tt,safe,route,p,s,mp['facet_zone'],mp['facet_offset'],cc,ss,row['pre_sha'],row['snapshot_sha'],explicit=True);need(v['sha']==panel['witness_sha'] and v['result']['complete'],'actual sealed region replay')
 req=sig_coords(canonical_sig(v['reference']['reference_signature']));ref=canonical_sig(v['reference']['reference_signature']);seen=validate(q,m,l)[1];need(len(req)==panel['requested_coordinates'] and int(seen.sum())==panel['old_measured_coords'] and not any(seen[i,j] for i,j in req),'same original pending facts and nonempty prefix')
 sigs=[]
 for r in v['result']['region']:
  cs=r['feasible_frontier'];sig=canonical_sig(r['current_signature']);
  if not cs:continue
  # Same physical current signature identifies actual branch targets and source facts; future residual alternatives do not require duplicated identical current probes.
  need(sig_coords(sig)==req,'same original requested facts not merely count')
  if sig==ref:
   candidate=dict(id='original',signature=sig,signature_sha=digest(sig),plan_sha=p.identity,subset=ss,action_sha=propose(p,s,safe,ss,'correct')['sha'],current_mass_units=v['reference']['reference_mass_units'],residual_nominal_units=int((sum(F(*b.mass) for z,j in enumerate(s.cursor) for b in p.batches[z][j:]))*2**22),continuations=len(cs),future_key=None)
  else:
   c=min(cs,key=lambda z:(key(z),z['sha']));built=_build_verified(q,m,l,tt,v,c['sha']);pp=built['plan'];st=start(pp,l.next_tick-1);subset=built['subset'];candidate=dict(id=c['sha'],signature=sig,signature_sha=digest(sig),plan_sha=pp.identity,subset=subset,action_sha=propose(pp,st,safe,subset,'correct')['sha'],current_mass_units=c['current_mass_units'],residual_nominal_units=c['mass_units'],continuations=len(cs),future_key_sha=digest([str(v) for v in key(c)]))
  sigs.append(candidate)
 need(len(sigs)==panel['feasible_signatures']==3 and sum(z['id']=='original' for z in sigs)==1 and len({z['action_sha'] for z in sigs})==3 and len({z['signature_sha'] for z in sigs})==3,'all exact distinct current physical signatures')
 origin=next(z for z in row['candidates'] if tuple(z['subset'])==ss);need(origin['status']=='qualified','actual original qualifier')
 return stamp(dict(seed=seed,tick=tick,archive_sha=prior['raw_sha'],region_archive_sha=y['sha'],archive_current_root_sha=row['snapshot_sha'],archive_current_owner_sha=row['pre_sha'],archive_current_rng=row['pre_rng'],archive_pre_chemistry=row['pre_chemistry'],source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,source=doc['source'],tree_pins=v['scope']['tree_pins'],frozen_weight=doc['weight'],archive_rest_clock=doc['rest_clock'],archive_rest_rng=doc['rest_rng'],archive_rest_owner_sha=doc['rest_sha'],archive_controller_root=a['root'],prefix_tick_ids=[r['frame']['tick'] for r in prefix],residual_pre_tick_ids=[r['frame']['tick'] for r in rows],prefix_coordinates=int(seen.sum()),prefix_ledger_seal=l.seal,prefix_measurement_sha=l.measured['sha'],prefix_seen_sha=l.seen['sha'],global_budget=l.budget,prefix_spent=l.spent,remaining_budget=v['result']['remaining_budget'],remaining_ticks=v['result']['remaining_ticks'],requested= v['reference']['requested'],requested_coordinates=len(req),requested_facts_sha=digest(sorted(req)),current_route=route,safe=safe,region_witness_sha=v['sha'],region_result_sha=v['result']['sha'],original_candidate_raw_sha=origin['sha'],original_actual_tonic_units=0,original_actual_tonic_scope='Y585 archived stock-only runner, no active tonic intervention',candidates=sorted(sigs,key=lambda z:(z['id']!='original',z['signature_sha'])),fixed_shared_tick_units=768,fixed_shared_cumulative_units=6144,physical_authority=False,additional_ticks=0))
if __name__=='__main__':print(json.dumps(lock(*map(Path,sys.argv[1:])),indent=2))
