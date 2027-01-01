"""Fixed prospective numeric-refusal-only same-nominee policy controls."""
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y590.frontier import need,stamp
PHASES=('shadow','stock_probe','active_preview','typed_stock_probe','typed_active_preview','committed')
SEEDS=(28711,28713,28717);ARMS=('original_event','event_typed_rescue')
def numeric_trigger(nom,stock,stage):
 """Original current actual zero branch numeric refusal only. Ordinary
 no-event/local/chemistry/readback/route refusals never trigger. No alternative
 nomination or candidate response information."""
 z=nom['selected']['zone'];r=stock['raw']['receipt'];de=r['deliveries'][z];return bool(stage['status']=='stock_branch_inverse_refusal' and stage['admitted_to_exact_preview'] is False and de is not None and de['status']=='numeric_refusal' and F(*de['mass'])==0 and not unpack(de['realized']).any() and not any(r['qualified']) and stock['raw']['actual_tonic_units']==0 and all(v is None or F(*v['mass'])==0 for v in r['deliveries']))
def typed_nomination(original,bundle,cur):
 t=bundle['typed'];z=original['selected']['zone'];need(t['scope']['zone']==z and t['scope']['owner_sha']==cur['owner_sha']==original['owner_sha'] and t['scope']['root_sha']==cur['root_sha']==original['root_sha'] and t['scope']['tick']==original['tick'] and t['old_current_units']==original['selected']['current_mass_units'] and t['new_current_units']<=t['old_current_units'] and t['new_full_pending_units']<=original['selected']['full_mass_units']==t['old_full_pending_units'],'same original pre-shadow nominated zone/fact and immutable nonincrease nominal current/suffix; typed candidate only, not re-nomination');return stamp(dict(kind='same_original_numeric_refusal_typed_candidate_only',original_nomination_sha=original['sha'],typed_map_sha=t['sha'],typed_proof_sha=bundle['proof']['sha'],owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=original['tick'],selected=dict(zone=z,current_mass_units=t['new_current_units']),physical_authority=False))
def compare(base,rescue):
 c0=base['status']=='qualified_complete_field';c1=rescue['status']=='qualified_complete_field';a=base['counts'];b=rescue['counts'];out=dict(status='both_complete' if c0 and c1 else 'rescue_only_complete' if c1 else 'original_only_complete' if c0 else 'both_refused',original_complete=c0,rescue_complete=c1,original_committed=a['committed'],rescue_committed=b['committed'],original_speculative=sum(a[k] for k in PHASES[:-1]),rescue_speculative=sum(b[k] for k in PHASES[:-1]),original_numeric_refusals=base['numeric_refusals'],rescue_original_numeric_refusals=rescue['numeric_refusals'],rescue_typed_nominal=rescue['typed_nominal'],rescue_typed_actual_commits=rescue['typed_commits'],both_complete_cost_comparison=c0 and c1,strict_full_route_benefit=False,completion_regression=bool(c0 and not c1),physical_authority=False,energy_authority=False)
 if c0 and c1:
  x,y=F(*base['final_ledger']['spent']),F(*rescue['final_ledger']['spent']);out.update(original_actual_branch=base['final_ledger']['spent'],rescue_actual_branch=rescue['final_ledger']['spent'],original_actual_tonic_units=base['actual_tonic_spent'],rescue_actual_tonic_units=rescue['actual_tonic_spent'],actual_committed_tick_saving=a['committed']-b['committed'],actual_branch_saving_units=int((x-y)*2**22),actual_tonic_saving_units=base['actual_tonic_spent']-rescue['actual_tonic_spent'],strict_full_route_benefit=bool(b['committed']<a['committed'] and y<=x and rescue['actual_tonic_spent']<=base['actual_tonic_spent']))
 elif c1 and not c0:out['strict_full_route_benefit']=True
 # With no selected typed actual action, all ordinary actions/predictor
 # states must be bitwise same, not claim speculative overhead equals zero.
 if rescue['typed_commits']==0:
  x=[(r['actual'],r['model_update'],r['post_ledger']) for r in base['records']];y=[(r['actual'],r['model_update'],r['post_ledger']) for r in rescue['records']];need(digest(x)==digest(y),'no actual typed commit cannot alter ordinary route physical state, model tape or ledger');out['no_typed_commit_exact_actual_route']=True
 else:out['no_typed_commit_exact_actual_route']=None
 return out
