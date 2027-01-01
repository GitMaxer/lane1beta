"""Existing Y584 actual exhaustive same-root candidate oracle.
No counterfactual trajectory stitching, no native ticks or held tuning."""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from collections import Counter
from fractions import Fraction as F
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y556.map import choose as geometry
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y584.audit import audit as audit_y584,raw
from experiments.knowledge_core_unification.yellow.y584.arbitration import proof_candidate
from experiments.knowledge_core_unification.yellow.y584.resources import need
from experiments.knowledge_core_unification.yellow.y485.online import digest
from .ledger import ledger,attach_candidate,actual_commit
from .arbitration import choose,progress
SEEDS=(28501,28503,28507);FRESH=(28531,28533,28537)
def archive_owner(path):
 b=path.read_bytes();doc=json.loads(b);seed=doc['seed'];need(seed in SEEDS and doc['status']=='complete','actual Y584 complete fixed owner')
 original=audit_y584(path);need(original['raw_sha']==hashlib.sha256(b).hexdigest() and original['matched_prefix']['identical_trajectory'],'independent original Y584 actual audit, one distinct matched trajectory')
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);src=doc['source'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-1','patient'));need(q.packet.h_sha==src['h_sha'] and q.packet.source_pin==src['source_pin'],'actual original source/h')
 g=geometry(q.packet.h()>0,caps,safety(src['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt);need(eq(asdict(p),src['plan']) and eq(asdict(g),src['g']),'original immutable physical plan/geometry')
 s=start(p,doc['rest_clock'][0]);arm=src['arms']['baseline_lex'];tot=Counter();reasons=Counter();details=[]
 for r in arm['records']:
  pre=r['pre_resource'];safe=safety(r['pre_chemistry']);active=tuple(r['shadow']['raw']['receipt']['frame']['active']);spec=[z for z in choices(p,s,safe) if set(z['subset'])<=set(active)];cand={tuple(c['subset']):c for c in r['candidates']}
  need(set(cand)=={tuple(z['subset']) for z in spec},'exhaustive original actual same-current candidate archive')
  current=ledger(p,s);pp=[];ll=[]
  for z in spec:
   c=cand[tuple(z['subset'])];pr=proof_candidate(p,s,z,c,pre,active,r['pre_sha'],r['snapshot_sha'],safe,'correct');need(eq(pr,c['proof']),'actual original qualified candidate proof replay')
   lp=attach_candidate(p,s,z,c,pr);pp.append(pr);ll.append(lp)
   if lp['status']=='qualified_actual_global_ledger':
    tot['qualified_candidates']+=1
    tot['qualified_horizon_lower_impossible']+=int(lp['actual_after']['necessary_remaining_ticks']>lp['actual_after']['remaining_horizon'])
  decision=choose(spec,pp,ll,pre,current,owner_sha=r['pre_sha'],root_sha=r['snapshot_sha'],plan_sha=p.identity,source_pin=p.source_pin,h_sha=p.h_sha,safe=safe,active=active)
  need(eq(decision['original_batch_first_diagnostic'],r['selected']),'original executed baseline archived selection')
  tot['groups']+=1;tot['evaluated_candidates']+=len(cand)
  for k in ('equal_progress_alternatives','tonic_eligible_alternatives','next_dominators'):tot[k]+=decision[k]
  shift=not eq(decision['progress_baseline'],r['selected']);tot['new_progress_baseline_diff']+=int(shift);tot['resource_changes']+=int(decision['changed'])
  for item in decision['alternatives']:reasons[item['reason']]+=1
  if shift or decision['changed']:
   zz={tuple(v['subset']):v for v in pp};lps={tuple(v['subset']):v for v in ll};base=zz[tuple(decision['progress_baseline'])];alt=zz[tuple(decision['resource'])]
   details.append(dict(root=r['snapshot_sha'],tick=s.next_tick,original=r['selected'],new_baseline=base['subset'],resource=alt['subset'],progress=progress(base),current_branch_mass_delta=decision['branch_mass_delta'],tonic_delta=decision['tonic_delta'],baseline_mass=base['cost_branch'],resource_mass=alt['cost_branch'],baseline_next_load=base['post']['previous_load'],resource_next_load=alt['post']['previous_load'],baseline_next_ca=base['post']['previous_ca_by_zone'],resource_next_ca=alt['post']['previous_ca_by_zone'],before_pending=current['pending_nominal'],baseline_pending=lps[tuple(base['subset'])]['actual_after']['pending_nominal'],resource_pending=lps[tuple(alt['subset'])]['actual_after']['pending_nominal'],counterfactual_sequence_authority=False))
  # Advance ONLY original ACTUAL committed selection. Never execute nor
  # stitch one-step new policy alternatives into a hypothetical route.
  ss=tuple(r['selected'] or ());chosen=cand[ss] if ss else r['shadow'];s,committed=actual_commit(p,s,raw(r),ss,chosen['sha']);tot['actual_ledger_ticks']+=1
 f=ledger(p,s);need(s.index==arm['route_ticks'] and f['complete'] and F(*f['actual_spent'])==F(*p.nominal) and arm['field']['status']=='qualified_support_assisted','original actual complete field exact nominal branch dose')
 return dict(seed=seed,archive_sha=original['raw_sha'],actual_groups=dict(tot),alternative_reasons=dict(reasons),one_step_details=details,actual_original_final_ledger=dict(spent=f['actual_spent'],nominal=f['nominal'],pending=f['pending_nominal'],complete=f['complete']),no_new_ticks=True,physical_authority=False)
def run(root):
 owners=[archive_owner(root/f'{s}.json') for s in SEEDS];tot=Counter();reasons=Counter()
 for o in owners:tot.update(o['actual_groups']);reasons.update(o['alternative_reasons'])
 # Preserve explicit zero counts in compact result.
 for k in ('groups','evaluated_candidates','qualified_candidates','equal_progress_alternatives','tonic_eligible_alternatives','next_dominators','resource_changes','new_progress_baseline_diff','qualified_horizon_lower_impossible','actual_ledger_ticks'):tot[k]+=0
 out=dict(status='one_step_archive_potential_unqualified' if tot['resource_changes'] else 'no_observed_resource_alternative',existing_owners=SEEDS,fresh_prospective_reserved=FRESH,owners=owners,totals=dict(tot),refusal_reasons=dict(reasons),counterfactual_sequence_authority=False,additional_ticks=0,physical_authority=False,energy_authority=False)
 return dict(out,sha=digest(out))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
