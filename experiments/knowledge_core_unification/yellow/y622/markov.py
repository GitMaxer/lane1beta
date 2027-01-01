"""Presealed Markov K1/K2 whole-current shortlist, no physical authority.
Y611 actual ledger and Y616 same-current alternative guards are reused,
not replaced by this detached nomination helper.
"""
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y616.protocol import shortlist
from experiments.knowledge_core_unification.yellow.y606.event_rank import prediction_material
from experiments.knowledge_core_unification.yellow.y557.plan import events

def seal_shortlist(panel,cur,model_before,pr,limit):
 body(panel);need(type(limit) is int and limit in (1,2) and cur['clock']==[panel['tick']-1]*2 and cur['resource']['tick']==panel['tick']-1,'current exact pre-shadow scope and fixed K')
 safe=tuple(panel['safe']);cs=panel['candidates'];prob=np.asarray(pr['markov']);need(prob.shape==(6,) and np.isfinite(prob).all() and np.all(prob>=0) and abs(float(prob.sum())-1)<1e-10,'actual locked Markov distribution')
 need(len({c['zone'] for c in cs})==len(cs) and all(0<=c['zone']<4 and safe[c['zone']] and list(c['requested'])==panel['requested'] and c['physical_authority'] is False for c in cs),'same original literal whole facet and complete current nominal panel')
 nominees=shortlist(cs,prob) if cs and panel['status']=='complete_nominal_proposal_panel' else []
 common=dict(requested_coordinates=panel.get('requested_coordinates'),requested_facts_sha=panel.get('requested_facts_sha'),owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=panel['tick'],pre_resource_sha=cur['resource']['sha'],panel_sha=panel['sha'],model_before_sha=model_before,prediction_material=prediction_material(pr),prediction_sha=digest(prediction_material(pr)),physical_authority=False,actual_commit_required=True)
 common_sha=digest(common)
 # Both arms seal the same ordered two candidates; only allowed prefix differs.
 children=[stamp(dict(common,status='sealed_pre_shadow_nomination',selected=c,order_index=i,common_sha=common_sha,mode='markov_presealed')) for i,c in enumerate(nominees)]
 return stamp(dict(common,status='sealed_pre_shadow_shortlist' if children else 'sealed_pre_shadow_no_nomination',common_sha=common_sha,allowed_count=limit,ordered=children,physical_authority=False))

def verify_shortlist(parent,panel,cur,model_before,pr,limit):
 body(parent);need(digest(parent)==digest(seal_shortlist(panel,cur,model_before,pr,limit)),'stale/reordered/changed before-shadow shortlist');return True

def validate_attempts(parent,attempts,route):
 """Only a full ordered prefix, alternate after earlier actual refusal.
 Binding and physical proofs must be independently replayed upstream via
 Y611/Y616; this function checks their ordered custody, not numerical truth.
 """
 body(parent);children=parent['ordered'][:parent['allowed_count']];need(len(attempts)<=len(children),'attempt beyond presealed K')
 selected=None
 for i,r in enumerate(attempts):
  child=children[i];body(child);z=child['selected']['zone'];need(r['nomination_sha']==child['sha'] and r['zone']==z and selected is None,'unsealed/out-of-order/after-qualified attempt')
  st=r['status']
  if st=='route_unavailable':need(z not in route,'route refusal contradicts actual observed shadow')
  elif st=='actual_route_exact_binding_refusal':need(z in route and r.get('binding_refusal') in ('actual route complete exact region required','identical before-route structural candidate under actual route, no substitution'),'binding refusal must be independently replayed and actual route available')
  else:
   proof=r['proof'];body(proof);need(z in route and proof['nomination_sha']==child['sha'] and proof['physical_authority'] is False and proof['actual_commit_required'] is True,'actual candidate proof is not for presealed current child')
   ok=bool(proof['qualified']);need(st==('preview_qualified' if ok else 'preview_refused'),'candidate qualification mismatch')
   if ok:selected=child;need(r['candidate_sha']==proof['candidate_preview_sha'],'selected preview proof mismatch')
 if selected is None:need(len(attempts)==len(children),'actual no-drive cannot silently omit later allowed candidate')
 else:need(len(attempts)==selected['order_index']+1,'after-qualified candidate forbidden')
 return selected

def admit_committed(parent,attempts,shadow,actual,selected_preview_sha):
 """Exact ordered current selected commit before model update; no new authority."""
 body(parent);r=shadow['raw'];s=shadow['scope'];sc=actual['resource']['scope'];route=tuple(r['receipt']['frame']['active']);selected=validate_attempts(parent,attempts,route)
 need(shadow['sha']==digest(r) and shadow['physical_authority'] is False and digest(actual)==selected_preview_sha and s['owner_sha']==sc['owner_sha']==parent['owner_sha'] and s['root_sha']==sc['root_sha']==parent['root_sha'] and s['tick']==sc['tick']==parent['tick'] and not r['receipt']['decision']['subset'] and r['actual_tonic_units']==0 and not any(r['receipt']['qualified']) and all(v is None or F(*v['mass'])==0 for v in r['receipt']['deliveries']),'actual same-root stock shadow and separately committed current receipt')
 if selected is None:
  need(digest(actual)==shadow['sha']==selected_preview_sha and not actual['receipt']['decision']['subset'],'true actual zero-drive shadow parity')
 else:
  z=selected['selected']['zone'];need(selected_preview_sha==attempts[-1]['candidate_sha'] and tuple(actual['receipt']['decision']['subset'])==(z,) and actual['receipt']['qualified'][z],'actual presealed selected current candidate qualified')
 return selected
