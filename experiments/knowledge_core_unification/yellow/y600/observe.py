"""Read-only actual stock probe proof; no active tonic even if minimum
conditional drive would be feasible. Native selected commit still required."""
import json
from fractions import Fraction as F
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y557.plan import propose
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,prepare,verify_prepared
from experiments.knowledge_core_unification.yellow.y590.frontier import need,stamp,canonical_sig,sig_coords
from experiments.knowledge_core_unification.yellow.y593.audit import replay
LL=tuple(LocalLimits() for _ in range(4));SH=SharedLimits(768,6144,0,'local')

def canonical(raw):
 r=json.loads(json.dumps(raw,separators=(',',':'),allow_nan=False));need(digest(r)==digest(raw),'unchanged native raw SHA at archived offline replay boundary');return r

def stock_proof(spec,stock,cur,p,s,cc,trees_raw,safe,route):
 raw=stock['raw'];ss=tuple(spec['subset']);scope=stock['scope'];need(spec['plan_sha']==p.identity and spec['action_sha']==propose(p,s,safe,ss,'correct')['sha'] and scope==asdict(Scope(cur['owner_sha'],cur['root_sha'],spec['action_sha'],s.next_tick,4,'observed_current')) and stock['sha']==digest(raw) and stock['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True),'exact same-current actual stock probe scope/root/rollback')
 need(tuple(raw['receipt']['frame']['active'])==tuple(route) and raw['actual_tonic_units']==0,'actual observed same top2 stock-only, no extra tonic')
 _,inv,_=replay(canonical(raw),p,s,cc,trees_raw,scope,canonical(cur['resource']),probe=True);prepared=prepare(Scope(**scope),raw['stock_rows'],ss,LL,SH);need(verify_prepared(prepared),'exact actual candidate-specific stock local comparator proof')
 local=prepared['joint']['local'];req=[local[z] for z in ss];minimum=sum(x['cost_units'] for x in req) if all(x['ready'] for x in req) else None
 inverse_ok=[];mass=F(0);r=raw['receipt']
 for z in range(4):
  de=r['deliveries'][z];measured=raw['measured_branch'][z]
  if de is not None:mass+=F(*de['mass'])
  if z not in ss:need((de is None or F(*de['mass'])==0) and measured is None,'no peer dose outside requested zones');continue
  ok=False
  if de is not None and de['status']=='exact' and np.any(unpack(de['realized'])>0) and measured is not None:
   u=unpack(de['realized']);want=u[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z]);a=np.asarray(measured,dtype='f8');need(a.shape==want.shape and np.isfinite(a).all(),'actual finite measured branch inverse');ok=bool(np.max(abs(a-want),initial=0)<=p.branch_tol)
  inverse_ok.append(ok)
 units=mass*2**22;need(units.denominator==1,'actual represented exact Q22 branch dose')
 ok=bool(all(inverse_ok) and all(r['qualified'][z] for z in ss) and prepared['status']=='prepared_full_conditional' and minimum==0 and units==spec['current_mass_units'])
 why='stock_actual_full_qualified_preview_only' if ok else 'stock_branch_inverse_refusal' if not all(inverse_ok) else 'stock_event_or_local_refusal'
 return stamp(dict(spec_sha=spec['sha'],id=spec['id'],owner_sha=scope['owner_sha'],root_sha=scope['root_sha'],action_sha=scope['action_sha'],tick=scope['tick'],qualified=ok,status=why,actual_mass_units=int(units),actual_requested_facts_sha=spec['requested_facts_sha'] if ok else None,actual_tonic_units=0,local_minimum_units=minimum,actual_stock_receipt_sha=stock['sha'],prepared_sha=prepared['sha'],stock_observed_zones=[z for z in ss if prepared['observations'][z] is not None],actual_branch_inverse_zones=inv,physical_authority=False))
