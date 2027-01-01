"""Fixed earliest repeated panel lock from independently audited Y590/Y584 archive."""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y562.epoch import begin
from experiments.knowledge_core_unification.yellow.y584.audit import audit as audit_y584
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import solve_current,sig_assignment,sig_coords,key,canonical_sig,need,stamp
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified
SEED=28501;TICK=61
def select_candidate(w):
 r=w['result'];ref=w['reference'];need(r['complete'],'complete exact detached geometry region')
 aa=[c for region in r['region'] for c in region['feasible_frontier'] if c['same_reference_batch_count'] and sig_assignment(c['current_signature'])!=sig_assignment(ref['reference_signature'])]
 need(aa,'actual same-facts same-batch changed-zone feasible signature');return min(aa,key=lambda c:(key(c),canonical_sig(c['current_signature']),c['sha']))
def build_lock(raw_path,region_path):
 b=raw_path.read_bytes();doc=json.loads(b);need(doc['seed']==SEED and doc['status']=='complete','fixed repeated original owner')
 a=audit_y584(raw_path);need(a['raw_sha']==hashlib.sha256(b).hexdigest() and a['matched_prefix']['identical_trajectory'],'independently audited original actual native scope')
 y=json.loads(region_path.read_text());need(y['sha']==digest({k:v for k,v in y.items() if k!='sha'}) and y['additional_ticks']==0,'locked detached Y590 archive result')
 # Earliest actual compatible positive panel across original fixed primary
 # owner ordering and chronological current groups. No resource/dose ranking.
 panels=[(o['seed'],p) for o in y['owners'] if o['stratum']=='Y584_actual_double_budget' for p in o['panels'] if p['same_batch_zone_changed_signatures']]
 owner,panel=min(panels,key=lambda v:(v[0],v[1]['tick']));need(owner==SEED and panel['tick']==TICK and panel['old_measured_coords']==0,'fixed earliest literal original request')
 w=world(SEED+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=SEED);q=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-1','patient'));src=doc['source'];tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt)
 g=choose(q.packet.h()>0,caps,safety(src['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt);need(eq(asdict(p),src['plan']) and eq(asdict(g),src['g']) and q.packet.h_sha==src['h_sha'],'original actual immutable source geometry')
 row=src['arms']['baseline_lex']['records'][0];need(row['receipt']['frame']['tick']==TICK and row['snapshot_sha']==panel['root_sha'],'actual first current root')
 s=start(p,doc['rest_clock'][0]);l=begin(q,m,doc['rest_clock'][0],p.budget,p.scale);safe=safety(row['pre_chemistry']);route=tuple(row['shadow']['raw']['receipt']['frame']['active']);ss=tuple(row['selected'])
 v=solve_current(q,m,l,tt,safe,route,p,s,g.facet_zone,g.facet_offset,cc,ss,row['pre_sha'],row['snapshot_sha'],explicit=True);need(v['sha']==panel['witness_sha'],'exact previously archived region scope')
 c=select_candidate(v);alt=_build_verified(q,m,l,tt,v,c['sha']);ref=v['reference'];req=sig_coords(canonical_sig(ref['reference_signature']))
 need(req==sig_coords(canonical_sig(c['current_signature'])) and len(req)==4 and len(ref['requested'])==1 and ref['reference_mass_units']==1010664 and c['current_mass_units']==1091133,'fixed literal requested facts and unequal nominal dose')
 origin=next(z for z in row['candidates'] if tuple(z['subset'])==ss);need(origin['status']=='qualified','actual original selected qualifier')
 lock=stamp(dict(seed=SEED,tick=TICK,raw_archive_sha=a['raw_sha'],detached_archive_sha=y['sha'],archive_rest_sha=doc['rest_sha'],archive_current_owner_sha=row['pre_sha'],archive_current_root_sha=row['snapshot_sha'],archive_current_rng=row['pre_rng'],archive_rest_clock=doc['rest_clock'],archive_pre_resource_sha=row['pre_resource']['sha'],archive_frozen_weight_sha=doc['frozen_weight_sha'],source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,original_plan_sha=p.identity,original_geometry_sha=g.identity,original_global_budget=l.budget,scale=l.scale,original_subset=ss,alternate_subset=alt['subset'],native_route=route,safe=safe,requested_facts_sha=digest(sorted(req)),requested_facets=len(ref['requested']),requested_coordinates=len(req),prefix_coordinates=0,original_nominal_current_units=ref['reference_mass_units'],alternate_nominal_current_units=c['current_mass_units'],alternate_nominal_residual_mass=alt['plan'].nominal,reference_signature_sha=digest(canonical_sig(ref['reference_signature'])),alternate_signature_sha=digest(canonical_sig(c['current_signature'])),archive_witness_sha=v['sha'],region_result_sha=v['result']['sha'],candidate_sha=c['sha'],alternate_plan_sha=alt['plan'].identity,original_selected_preview_sha=origin['sha'],original_actual_tonic_units=row['actual_tonic_units'],geometry_plus_dose=True,physical_authority=False))
 return lock
if __name__=='__main__':print(json.dumps(build_lock(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
