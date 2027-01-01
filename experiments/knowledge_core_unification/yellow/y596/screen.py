"""Same-current actual candidate-specific branch/comparator availability screen.
No extrapolation from gain, stock event proxy or peer inputs; no physical authority.
"""
from fractions import Fraction as F
import json
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y557.plan import propose
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,prepare,verify_prepared
from experiments.knowledge_core_unification.yellow.y590.frontier import need,stamp,body,canonical_sig,sig_coords
from experiments.knowledge_core_unification.yellow.y584.arbitration import proof_candidate
from experiments.knowledge_core_unification.yellow.y593.audit import replay
LL=tuple(LocalLimits() for _ in range(4));SH=SharedLimits(768,6144,0,'local')

def archive_representation(raw):
 """Existing offline replay expects JSON list ticks, not native tuples."""
 r=json.loads(json.dumps(raw,separators=(',',':'),allow_nan=False));need(digest(r)==digest(raw),'unchanged native receipt digest at JSON replay boundary');return r

def check_stock(raw,plan,state,subset):
 """Check actual independently replayed inversion against actual represented
 delivery, not predicted source amplitude/gain alone. Event may be absent."""
 r=raw['receipt'];need(tuple(r['decision']['subset'])==tuple(subset) and raw['actual_tonic_units']==0,'actual stock same-candidate request, no tonic')
 rows=[];mass=F(0);all_exact=True
 for z in range(4):
  de=r['deliveries'][z];measured=raw['measured_branch'][z]
  if de is not None:mass+=F(*de['mass'])
  if z not in subset:
   need((de is None or F(*de['mass'])==0) and measured is None,'no peer/source injection outside actual requested zones');continue
  q=dict(zone=z,positive_exact=False,actual_inverse=False,actual_inverse_error=None,physical_authority=False)
  if de is not None and de['status']=='exact' and np.any(unpack(de['realized'])>0):
   q['positive_exact']=True;u=unpack(de['realized']);want=u[list(plan.electrodes[z])].astype('f8')*np.asarray(plan.gains[z]);
   if measured is not None:
    a=np.asarray(measured,dtype='f8');need(a.shape==want.shape and np.isfinite(a).all(),'actual finite branch inverse');er=float(np.max(abs(a-want),initial=0));q.update(actual_inverse=bool(er<=plan.branch_tol),actual_inverse_error=er)
  all_exact&=q['positive_exact'] and q['actual_inverse'];rows.append(q)
 nominal=sum((F(*plan.batches[z][state.cursor[z]].mass) for z in subset),F(0));need(not all_exact or mass==nominal,'actual exact represented current nominal branch mass')
 return dict(rows=rows,all_exact=all_exact,actual_mass=[mass.numerator,mass.denominator],nominal_mass=[nominal.numerator,nominal.denominator],physical_authority=False)

def probe(plan,state,codecs,trees_raw,spec,stock,current,safe,route):
 """Independent actual stock replay and exact conditional minimum, one
 actual candidate-specific observation per current same-root signature."""
 scope=stock['scope'];raw=stock['raw'];ss=tuple(spec['subset']);need(spec['plan_sha']==plan.identity and spec['action_sha']==propose(plan,state,safe,ss,'correct')['sha'],'exact candidate action plan/current pin')
 need(stock['sha']==digest(raw) and scope==asdict(Scope(current['owner_sha'],current['root_sha'],spec['action_sha'],state.next_tick,4,'observed_current')) and stock['restored']==dict(root_sha=current['root_sha'],rng=current['rng'],clock=current['clock'],resource_sha=current['resource']['sha'],same_life=True),'same current candidate actual root/clock/RNG/rollback receipt')
 need(tuple(raw['receipt']['frame']['active'])==tuple(route),'actual unchanged current top2 route')
 _,inv,lc=replay(archive_representation(raw),plan,state,codecs,trees_raw,scope,current['resource'],probe=True);b=check_stock(raw,plan,state,ss)
 prepared=prepare(Scope(**scope),raw['stock_rows'],ss,LL,SH);need(verify_prepared(prepared),'exact repeated same-action conditional minimum')
 local=prepared['joint']['local'];req=[local[z] for z in ss];cost=sum(x['cost_units'] for x in req) if all(x['ready'] for x in req) else None
 full=prepared['status']=='prepared_full_conditional';need(full==(cost is not None and cost<=SH.remaining),'exact all-requested joint conditional minimum under unchanged cap')
 ok=bool(b['all_exact'] and full);why='conditional_available_only' if ok else 'actual_branch_inverse_refusal' if not b['all_exact'] else 'actual_local_or_shared_cap_refusal'
 return stamp(dict(candidate_id=spec['id'],signature_sha=spec['signature_sha'],owner_sha=scope['owner_sha'],root_sha=scope['root_sha'],action_sha=scope['action_sha'],tick=scope['tick'],stock_sha=stock['sha'],prepared=prepared,branch=b,local_cost_units=cost,local_statuses=[dict(zone=z,status=local[z]['status'],reason=local[z]['reason'],cost_units=local[z]['cost_units'],stock_count=local[z]['stock_count']) for z in ss],required_inverse_checks=inv,actual_local_checks=lc,admitted_to_exact_active_preview=ok,status=why,physical_authority=False))

def qualify(plan,state,codecs,trees_raw,spec,stock,screen,active_preview,current,safe,route):
 need(eq(probe(plan,state,codecs,trees_raw,spec,stock,current,safe,route),screen),'recomputed exact same-candidate stock screen');pr=screen['prepared'];ss=tuple(spec['subset']);raw=stock['raw'];sha=stock['sha'];kind=None
 if screen['admitted_to_exact_active_preview']:
  if screen['local_cost_units']==0:
   need(active_preview is None,'stock only when exact minimum zero');kind='stock'
  else:
   need(active_preview is not None,'actual conditional active preview required');kind='joint';raw=active_preview['raw'];sha=active_preview['sha'];scope=active_preview['scope'];need(sha==digest(raw) and eq(scope,stock['scope']) and eq(active_preview['restored'],stock['restored']) and tuple(raw['receipt']['frame']['active'])==tuple(route),'actual active preview exact same-candidate root/route/rollback');replay(archive_representation(raw),plan,state,codecs,trees_raw,scope,current['resource'],prepared=pr)
 else:need(active_preview is None,'screen refusal may never execute a positive active preview')
 ok=bool(kind is not None and raw['actual_tonic_units']==screen['local_cost_units'] and all(raw['receipt']['qualified'][z] for z in ss) and (kind!='joint' or raw['joint_local_group']['verified']))
 mass=sum((F(*v['mass']) for v in raw['receipt']['deliveries'] if v is not None),F(0));c=dict(subset=ss,status='qualified' if ok else 'refused',stock_probe=stock,prepared=pr,active_preview=active_preview,execution_kind=kind,raw=raw,sha=sha,cost_branch=[mass.numerator,mass.denominator],cost_tonic=raw['actual_tonic_units'],physical_authority=False)
 nominal=F(spec['current_mass_units'],2**22);need(not ok or mass==nominal,'actual current original same-fact exact nominal represented mass')
 if not screen['branch']['all_exact']:
  # The general Y584 proof only accepts full conditional candidates after
  # their active preview. Here a separately independently replayed branch
  # numeric/inverse refusal intentionally forbids that preview.
  proof=stamp(dict(status='refused',scope=stock['scope'],source_pin=plan.source_pin,h_sha=plan.h_sha,plan_sha=plan.identity,coordinates=0,facets=0,qualified_count=0,cost_branch=c['cost_branch'],cost_tonic=c['cost_tonic'],raw_sha=sha,branch_screen_sha=screen['sha'],physical_authority=False,energy_authority=False))
 else:proof=proof_candidate(plan,state,dict(subset=ss,mass=[nominal.numerator,nominal.denominator]),c,current['resource'],tuple(route),current['owner_sha'],current['root_sha'],safe,'correct')
 need((proof['status']=='qualified')==ok,'actual physical candidate qualification agrees with proof')
 return c,proof

def eq(a,b):return digest(a)==digest(b)
def seal_selection(lock,current,observations):
 """All fixed physical signatures tested, select only native qualified previews.
 Lex same factual request -> exact represented branch dose -> actual tonic ->
 physical signature. No inference of total resource from lex dose. No commit.
 """
 body(lock);ids={z['id']:z for z in lock['candidates']};need(len(ids)==len(lock['candidates'])==3 and {z['id'] for z in observations}==set(ids) and len(observations)==3,'all predeclared current distinct candidate signatures, no removal/replacement')
 rows=[]
 for row in observations:
  spec=ids[row['id']];r=row['screen'];proof=row['proof'];body(r);body(proof)
  need(r['candidate_id']==spec['id'] and r['signature_sha']==spec['signature_sha'] and r['owner_sha']==current['owner_sha'] and r['root_sha']==current['root_sha'] and r['tick']==lock['tick'] and r['action_sha']==spec['action_sha'],'current candidate-specific actual evidence, no cross-action peer borrowing')
  need(proof['scope']['owner_sha']==current['owner_sha'] and proof['scope']['root_sha']==current['root_sha'] and proof['scope']['tick']==lock['tick'] and proof['scope']['action_sha']==spec['action_sha'] and proof['source_pin']==lock['source_pin'] and proof['h_sha']==lock['h_sha'],'same current exact source/root candidate proof')
  qualified=proof['status']=='qualified'
  need(not qualified or r['admitted_to_exact_active_preview'] and proof['coordinates']==lock['requested_coordinates'] and proof['facets']==len(lock['requested']) and proof['cost_tonic']==r['local_cost_units'] and F(*proof['cost_branch'])==F(spec['current_mass_units'],2**22),'actual same requested fact count and explicit physical signature exact dose')
  rows.append(dict(id=spec['id'],signature_sha=spec['signature_sha'],screen_sha=r['sha'],proof_sha=proof['sha'],qualified=qualified,mass=proof['cost_branch'],tonic=proof['cost_tonic'],reason=r['status']))
 q=[v for v in rows if v['qualified']];best=min(q,key=lambda v:(F(*v['mass']),v['tonic'],v['signature_sha'])) if q else None
 return stamp(dict(status='preview_only_selected' if best else 'all_current_candidates_refuse',selected=best['id'] if best else None,qualified_ids=sorted(x['id'] for x in q),rows=sorted(rows,key=lambda x:x['signature_sha']),scope=dict(owner_sha=current['owner_sha'],root_sha=current['root_sha'],tick=lock['tick'],h_sha=lock['h_sha'],source_pin=lock['source_pin'],requested_facts_sha=lock['requested_facts_sha'],prefix_ledger_seal=lock['prefix_ledger_seal']),physical_authority=False,actual_commit_required=True))
