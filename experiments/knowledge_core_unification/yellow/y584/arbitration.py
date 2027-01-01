"""Conservative exact same-current physiological arbitration.
No native authority; candidate qualification comes from actual branch/
local/native event receipts, separately committed raw parity mandatory."""
from dataclasses import asdict
from fractions import Fraction as F
import math
from experiments.knowledge_core_unification.yellow.y485.online import digest,pair
from experiments.knowledge_core_unification.yellow.y557.plan import propose,transition
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,verify_prepared,actual_local_group
from .resources import need,body,stamp,verify_state,verify_transition
def eq(a,b):return digest(a)==digest(b)
def progress(plan,state,ss):
 """Only actual qualified complete current whole-batch support, not
 inferred facts. Whole facet positions fixed by Y556/Y557."""
 coords=set();facets=set()
 for z in ss:
  b=plan.batches[z][state.cursor[z]]
  for pos in b.positions:
   coords.add((z,pos));facets.add((z,pos//4))
 return len(facets),len(coords)
def proof_candidate(plan,state,spec,c,pre_resource,active,owner_sha,root_sha,safe,mode='correct'):
 ss=tuple(spec['subset']);need(tuple(c['subset'])==ss and set(ss)<=set(active) and c['physical_authority'] is False,'actual evaluated candidate scope')
 d=propose(plan,state,tuple(safe),ss,mode);scope=asdict(Scope(owner_sha,root_sha,d['sha'],d['tick'],4,'observed_current'))
 stock=c['stock_probe'];need(eq(stock['scope'],scope),'actual same-root stock branch probe')
 prepared=c['prepared'];need(verify_prepared(prepared) and eq(prepared['scope'],scope) and tuple(prepared['requested'])==ss,'actual same action conditional joint plan')
 raw=c['raw'];rec=raw['receipt'];need(eq(rec['decision'],d) and tuple(rec['frame']['active'])==tuple(active) and digest(raw)==c['sha'],'actual current candidate raw receipt')
 verify_transition(raw['resource'],pre_resource,scope,rec['frame'])
 # Independently replay Y557 factual branch/event/inverse transition;
 # original raw tree witness checked by native execution and full audit.
 ns,replay=transition(plan,state,d,rec['deliveries'],rec['frame'],rec['readback']);need(eq(replay,rec),'actual factual branch/event transition')
 mass=sum((F(*v['mass']) for v in rec['deliveries'] if v is not None),F(0));u=raw['actual_tonic_units']
 full=prepared['status']=='prepared_full_conditional'
 if not full:
  need(c['execution_kind'] is None and c['active_preview'] is None and eq(raw,stock['raw']),'missing/full conditional refusal');ok=False
 else:
  if prepared['joint']['selected_units']==0:
   need(c['execution_kind']=='stock' and c['active_preview'] is None and eq(raw,stock['raw']) and raw['joint_local_group'] is None,'actual zero tonic stock action')
   local=True
  else:
   a=c['active_preview'];need(c['execution_kind']=='joint' and a is not None and eq(a['scope'],scope) and eq(a['raw'],raw),'actual staged active preview')
   after=[v['after'] if v is not None else None for v in raw['local_rows']]
   g=actual_local_group(prepared,after);need(eq(g,raw['joint_local_group']),'actual current local group receipt')
   local=g['verified']
  ok=bool(local and all(rec['qualified'][z] for z in ss) and u==prepared['joint']['selected_units'])
  need(F(*c['cost_branch'])==mass and c['cost_tonic']==u,'actual represented candidate branch/tonic cost')
 need(c['status']==('qualified' if ok else 'refused'),'actual qualified candidate status')
 if ok:
  need(type(u) is int and u>=0 and mass==F(*spec['mass']) and all(rec['qualified'][z]==(z in ss) for z in range(4)),'full actual selected subset qualifier/nominal exact mass')
  facets,coords=progress(plan,state,ss)
 else:facets=coords=0
 return stamp(dict(subset=ss,status='qualified' if ok else 'refused',scope=scope,pre_resource_sha=pre_resource['sha'],plan_sha=plan.identity,source_pin=plan.source_pin,h_sha=plan.h_sha,safe=list(safe),active=list(active),cost_branch=pair(mass),cost_tonic=u,qualified_count=len(ss) if ok else 0,facets=facets,coordinates=coords,post=raw['resource']['post'],resource_sha=raw['resource']['sha'],raw_sha=c['sha'],physical_authority=False,energy_authority=False))
LOW_VECTORS=('ado','zone_load','effective_load','previous_load','previous_ca_by_zone')
LOW_SCALARS=('global_ado','previous_ca')
def dominance(a,b):
 """a versus baseline b: no represented tolerance, no compensation."""
 verify_state(a);verify_state(b);need(a['tick']==b['tick'],'same observed current tick')
 if a['phase']!=b['phase'] or a['phase']!='awake':return False,False
 directions=[]
 directions.extend((x>=y,x>y) for x,y in zip(a['atp'],b['atp'],strict=True))
 for k in LOW_VECTORS:directions.extend((x<=y,x<y) for x,y in zip(a[k],b[k],strict=True))
 for k in LOW_SCALARS:directions.append((a[k]<=b[k],a[k]<b[k]))
 return all(x for x,y in directions),any(y for x,y in directions)
def resource_key(v):
 q=v['post'];out=tuple(-x for x in q['atp'])
 for k in LOW_VECTORS:out+=tuple(q[k])
 for k in LOW_SCALARS:out+=(q[k],)
 return out+(tuple(v['subset']),)
def baseline_key(v):return (-v['qualified_count'],F(*v['cost_branch']),v['cost_tonic'],tuple(v['subset']))
def arbitrate(specs,proofs,pre_resource,*,owner_sha,root_sha,plan_sha,source_pin,h_sha,safe,active):
 """Both arms run exact exhaustive same candidate coverage. A strict
 physiology improvement is possible only inside baseline's exact-dose
 tie class; preserve maximal original batch count and factual progress."""
 verify_state(pre_resource);need(len(safe)==4 and all(type(z) is bool for z in safe) and len(active) in (1,2) and len(set(active))==len(active) and all(type(z) is int and 0<=z<4 for z in active) and len(specs)<=3,'actual native top2 exhaustive bounded candidate scope')
 spec={tuple(v['subset']):v for v in specs};cand={tuple(v['subset']):v for v in proofs}
 need(len(spec)==len(specs) and len(cand)==len(proofs) and set(spec)==set(cand),'complete unique every feasible evaluated subset')
 qualified=[];actions=set()
 for ss,v in cand.items():
  body(v);p=spec[ss];s=v['scope'];Scope(**s).validate();need(s['kind']=='observed_current' and s['n_zones']==4 and s['action_sha'] not in actions,'distinct actual current action proof');actions.add(s['action_sha']);verify_state(v['post'])
  need(ss==tuple(sorted(set(ss))) and ss and set(ss)<=set(active) and all(safe[z] for z in ss) and v['physical_authority'] is v['energy_authority'] is False and v['pre_resource_sha']==pre_resource['sha'] and v['plan_sha']==plan_sha and v['source_pin']==source_pin and v['h_sha']==h_sha and v['safe']==list(safe) and v['active']==list(active) and s['owner_sha']==owner_sha and s['root_sha']==root_sha and s['tick']==pre_resource['tick']+1==v['post']['tick'],'same current source/h/map/root/safety/top2 observed preview')
  need(v['status'] in ('qualified','refused') and F(*p['mass'])>0 and F(*v['cost_branch'])>=0,'actual current status/represented mass')
  if v['status']=='qualified':
   need(v['qualified_count']==len(ss) and type(v['cost_tonic']) is int and v['cost_tonic']>=0 and F(*v['cost_branch'])==F(*p['mass']) and type(v['facets']) is int and type(v['coordinates']) is int and 0<v['facets']<=v['coordinates']<=128,'maximum qualified original batch obligation and actual factual progress')
   qualified.append(v)
  else:need(v['qualified_count']==v['facets']==v['coordinates']==0,'partial/refused candidate not physical progress authority')
 base=min(qualified,key=baseline_key) if qualified else None;alts=[];reasons=[];ties=0
 if base:
  for v in sorted(qualified,key=baseline_key):
   if v is base:continue
   ss=tuple(v['subset'])
   if v['qualified_count']!=base['qualified_count']:why='fewer_qualified_batches'
   elif F(*v['cost_branch'])>F(*base['cost_branch']) or v['cost_tonic']>base['cost_tonic']:why='higher_exact_dose'
   else:
    # Since baseline already minimizes mass and then tonic among maximal
    # batches, a no-higher-dose alternative MUST be an exact dose tie.
    need(F(*v['cost_branch'])==F(*base['cost_branch']) and v['cost_tonic']==base['cost_tonic'],'baseline lex exact-dose tie theorem')
    ties+=1
    if v['facets']<base['facets'] or v['coordinates']<base['coordinates']:why='less_factual_progress'
    else:
     no_worse,strict=dominance(v['post'],base['post']);why='dominates' if no_worse and strict else 'equal_or_no_strict_improvement' if no_worse else 'resource_tradeoff_or_phase'
     if why=='dominates':alts.append(v)
   reasons.append(dict(subset=ss,reason=why))
 win=min(alts,key=resource_key) if alts else base
 return stamp(dict(owner_sha=owner_sha,root_sha=root_sha,pre_resource_sha=pre_resource['sha'],plan_sha=plan_sha,source_pin=source_pin,h_sha=h_sha,active=list(active),safe=list(safe),candidate_sha=[cand[k]['sha'] for k in sorted(cand)],tested=[list(k) for k in sorted(cand)],qualified=len(qualified),max_qualified_count=base['qualified_count'] if base else 0,baseline=base['subset'] if base else None,resource=win['subset'] if win else None,exact_dose_ties=ties,dominators=len(alts),changed=bool(base and win is not base),alternatives=reasons,strict_zero_tolerance=True,physical_authority=False,energy_authority=False))
