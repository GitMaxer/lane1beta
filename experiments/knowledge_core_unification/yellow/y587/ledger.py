"""Exact immutable global branch dose ledger under factual batch progress."""
from fractions import Fraction as F
import math
from experiments.knowledge_core_unification.yellow.y485.online import digest,pair
from experiments.knowledge_core_unification.yellow.y557.plan import verify,transition,propose,pin
from experiments.knowledge_core_unification.yellow.y584.resources import need,body,stamp
def _sum_batch(batches):return sum((F(*b.mass) for b in batches),F(0))
def ledger(plan,state):
 """Already executed current state, including explicit partial/refusal."""
 need(verify(plan),'actual immutable physical source plan')
 n=len(plan.batches);cur=tuple(state.cursor)
 need(len(cur)==n and all(type(j) is int and 0<=j<=len(plan.batches[z]) for z,j in enumerate(cur)) and type(state.index) is int and 0<=state.index<=plan.max_ticks and type(state.next_tick) is int and state.next_tick>=1 and pin(state.chain) and state.status in ('running','support_complete','horizon_refusal'),'actual bounded current cursor/clock')
 spent=F(*state.spent);nom=F(*plan.nominal);budget=F(*plan.budget)
 consumed=sum((_sum_batch(plan.batches[z][:j]) for z,j in enumerate(cur)),F(0));remaining=sum((_sum_batch(plan.batches[z][j:]) for z,j in enumerate(cur)),F(0))
 need(spent==consumed and consumed+remaining==nom and 0<=spent<=budget,'exact consumed+pending immutable nominal invariant, no failed positive committed dose')
 demand=tuple(len(plan.batches[z])-j for z,j in enumerate(cur));complete=not any(demand);available=budget-spent;need(remaining<=available,'exact remaining completion branch dose feasible')
 if complete:need(spent==nom and remaining==0 and state.status=='support_complete','complete final exact nominal branch mass')
 else:need(state.status==('horizon_refusal' if state.index==plan.max_ticks else 'running'),'explicit actual partial route status')
 # A necessary scheduling horizon bound only, not a future event forecast.
 lower=max(max(demand),math.ceil(sum(demand)/plan.active_cap)) if demand else 0
 return stamp(dict(plan_sha=plan.identity,source_pin=plan.source_pin,h_sha=plan.h_sha,chain=state.chain,index=state.index,tick=state.next_tick,cursor=cur,nominal=pair(nom),budget=pair(budget),actual_spent=pair(spent),consumed_nominal=pair(consumed),pending_nominal=pair(remaining),remaining_budget=pair(available),complete=complete,remaining_demands=demand,necessary_remaining_ticks=lower,remaining_horizon=plan.max_ticks-state.index,branch_completion_feasible=True,physical_authority=False))
def step_projection(plan,state,ss):
 """Immutable exact pending batch arithmetic only (no event approval)."""
 before=ledger(plan,state);need(state.status=='running' and state.index<plan.max_ticks,'current running route only');ss=tuple(ss)
 need(ss==tuple(sorted(set(ss))) and len(ss)<=plan.active_cap and all(type(z) is int and 0<=z<len(plan.batches) and state.cursor[z]<len(plan.batches[z]) for z in ss),'explicit pending whole batch subset')
 mass=sum((F(*plan.batches[z][state.cursor[z]].mass) for z in ss),F(0));spent=F(*before['actual_spent']);remaining=F(*before['pending_nominal']);available=F(*before['remaining_budget']);need(mass<=remaining and mass<=available,'exact current global remaining branch budget')
 cur=tuple(j+int(z in ss) for z,j in enumerate(state.cursor));after_spent=spent+mass;after_pending=remaining-mass
 need(after_spent+after_pending==F(*before['nominal']) and after_pending<=available-mass,'exact remaining nominal mass after any fully qualified action')
 demand=tuple(len(plan.batches[z])-j for z,j in enumerate(cur));lb=max(max(demand),math.ceil(sum(demand)/plan.active_cap)) if demand else 0
 return stamp(dict(before_sha=before['sha'],plan_sha=plan.identity,subset=ss,mass=pair(mass),cursor=cur,next_index=state.index+1,next_tick=state.next_tick+1,spent=pair(after_spent),pending=pair(after_pending),remaining_budget=pair(available-mass),complete=not any(demand),necessary_remaining_ticks=lb,remaining_horizon=plan.max_ticks-state.index-1,physical_authority=False))
def attach_candidate(plan,state,spec,c,proof):
 """Actual qualified candidate transition independently replayed and
 pinned to exact global dose after current preview. Refused candidates
 have no pending ledger advancement; speculative mass not debited."""
 body(proof);ss=tuple(spec['subset']);need(tuple(proof['subset'])==ss and tuple(c['subset'])==ss and proof['plan_sha']==plan.identity and proof['source_pin']==plan.source_pin and proof['h_sha']==plan.h_sha and proof['raw_sha']==c['sha'] and digest(c['raw'])==c['sha'] and c['status']==proof['status'] and proof['physical_authority'] is False,'actual same-source current candidate proof')
 before=ledger(plan,state)
 if proof['status']!='qualified':
  return stamp(dict(before=before,proof_sha=proof['sha'],subset=ss,projected=None,actual_after=None,status='refused_no_committed_progress',physical_authority=False))
 rec=c['raw']['receipt'];d=propose(plan,state,tuple(rec['decision']['safe']),ss,rec['decision']['mode'])
 need(digest(d)==digest(rec['decision']),'actual current physical plan/branch proposal')
 ns,r=transition(plan,state,d,rec['deliveries'],rec['frame'],rec['readback']);need(digest(r)==digest(rec),'actual factual branch/event/inverse transition replay')
 projected=step_projection(plan,state,ss);after=ledger(plan,ns)
 mass=sum((F(*v['mass']) for v in rec['deliveries'] if v is not None),F(0));need(mass==F(*projected['mass'])==F(*proof['cost_branch'])==F(*spec['mass']) and all(rec['qualified'][z]==(z in ss) for z in range(len(plan.batches))),'exact actual fully qualified positive branch dose')
 need(tuple(after['cursor'])==tuple(projected['cursor']) and F(*after['actual_spent'])==F(*projected['spent']) and F(*after['pending_nominal'])==F(*projected['pending']) and after['complete']==projected['complete'] and after['index']==projected['next_index'] and after['tick']==projected['next_tick'],'actual after-state exactly equals immutable dose ledger projection')
 return stamp(dict(before=before,proof_sha=proof['sha'],subset=ss,projected=projected,actual_after=after,status='qualified_actual_global_ledger',physical_authority=False))
def actual_commit(plan,state,raw,selected,preview_sha):
 """Actual separate commit only; assert no-positive no-dose shadow and
 exact selected raw parity. No speculative candidate can debit ledger."""
 need(digest(raw)==preview_sha,'actual selected separately committed raw parity')
 rec=raw['receipt'];ss=tuple(selected or ());d=propose(plan,state,tuple(rec['decision']['safe']),ss,rec['decision']['mode']);need(digest(d)==digest(rec['decision']),'actual committed current scope')
 ns,r=transition(plan,state,d,rec['deliveries'],rec['frame'],rec['readback']);need(digest(r)==digest(rec) and all(rec['qualified'][z]==(z in ss) for z in range(len(plan.batches))),'committed source qualification or no-dose shadow')
 proj=step_projection(plan,state,ss);actual=ledger(plan,ns);mass=sum((F(*v['mass']) for v in rec['deliveries'] if v is not None),F(0))
 need(mass==F(*proj['mass']) and F(*actual['actual_spent'])==F(*proj['spent']) and F(*actual['pending_nominal'])==F(*proj['pending']) and tuple(actual['cursor'])==tuple(proj['cursor']),'actual committed exact global dose invariant')
 return ns,stamp(dict(projection=proj,actual=actual,preview_sha=preview_sha,physical_authority=False))
