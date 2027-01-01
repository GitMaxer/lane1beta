"""Detached staged N-zone current stock-probe → conditional joint plan →
before-action local verification. No physical authority; native actual
preview then separate commit mandatory.
"""
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y559.joint import Scope,LocalLimits,SharedLimits,observation,allocate,verify,chem_safe,check,pack,unpack,digest,pin,require,Q,BASE,GUARD,CELLS

def eq(a,b):return digest(a)==digest(b)
def stamp(data):return dict(data,sha=digest(data))
def body(v):
 require(v['sha']==digest({k:x for k,x in v.items() if k!='sha'}),'current staged receipt SHA');return {k:x for k,x in v.items() if k!='sha'}

def pre_receipt(scope,z,input_sha,pool_sha,chem,gap,slope,eligible,stock):
 scope.validate();require(type(z) is int and 0<=z<scope.n_zones and pin(input_sha) and pin(pool_sha),'current actual pre-call input/pool pins')
 g,k,e,s=check(gap,slope,eligible,stock);chem_safe(chem,scope,z,'local')
 return stamp(dict(scope=asdict(scope),zone=z,input_sha=input_sha,pool_sha=pool_sha,chem=chem,gap=pack(g),slope=pack(k),eligible=pack(e),stock=pack(s),physical_authority=False))
def check_pre(pre,scope,z):
 body(pre);require(eq(pre['scope'],asdict(scope)) and pre['zone']==z and pin(pre['input_sha']) and pin(pre['pool_sha']) and pre['physical_authority'] is False,'same actual owner/root/action/tick local pre-call')
 return check(unpack(pre['gap']),unpack(pre['slope']),unpack(pre['eligible']),unpack(pre['stock']))

def stock_receipt(pre,actual_tonic,actual_spike,actual_gap,*,positive_branch_witness):
 scope=Scope(**pre['scope']);z=pre['zone'];g,k,e,s=check_pre(pre,scope,z)
 u=np.asarray(actual_tonic);a=np.asarray(actual_spike);v=np.asarray(actual_gap,dtype='f8')
 require(u.shape==a.shape==v.shape==(CELLS,) and u.dtype==np.float32 and a.dtype==np.bool_ and np.isfinite(u).all() and np.isfinite(v).all() and type(positive_branch_witness) is bool,'actual stock same-action physical local output')
 verified=bool(positive_branch_witness and np.all(u==BASE) and np.array_equal(a,s) and np.array_equal(v,g))
 return stamp(dict(pre=pre,actual_tonic=pack(u),actual_spike=pack(a),actual_gap=pack(v),positive_branch_witness=positive_branch_witness,verified=verified,status='observed_stock_comparator' if verified else 'stock_probe_refusal',physical_authority=False))

def prepare(scope,rows,requested,local_limits,shared):
 scope.validate();require(len(rows)==scope.n_zones,'explicit local rows including missing peers')
 obs=[]
 for z,r in enumerate(rows):
  if r is None:obs.append(None);continue
  body(r);g,k,e,s=check_pre(r['pre'],scope,z)
  replay=stock_receipt(r['pre'],unpack(r['actual_tonic']),unpack(r['actual_spike']),unpack(r['actual_gap']),positive_branch_witness=r['positive_branch_witness'])
  require(eq(replay,r),'actual same-action stock local comparator witness replay')
  if not r['verified']:obs.append(None);continue
  obs.append(observation(scope,z,g,k,e,s,r['pre']['chem'],r['sha']))
 joint=allocate(scope,obs,requested,local_limits,shared)
 status='prepared_full_conditional' if joint['status']=='full_local_conditional' else 'partial_or_missing_refusal'
 return stamp(dict(scope=asdict(scope),requested=list(requested),rows=rows,observations=obs,local_limits=[asdict(v) for v in local_limits],shared=asdict(shared),joint=joint,status=status,physical_authority=False))
def verify_prepared(prepared):
 body(prepared);scope=Scope(**prepared['scope']);ll=[LocalLimits(**v) for v in prepared['local_limits']];shared=SharedLimits(**prepared['shared']);p=prepare(scope,prepared['rows'],tuple(prepared['requested']),ll,shared)
 require(eq(p,prepared),'deterministic actual stock probe/joint action staging')
 return True

def before_apply(prepared,scope,z,current):
 """Re-read actual stock comparator BEFORE proposed tonic at this P.step.
 If an earlier zone intervention changed any current pre-call pin, chemistry,
 or comparator, refuse instead of recomputing from a treated trajectory.
 """
 verify_prepared(prepared);scope.validate()
 base=dict(stage_sha=prepared['sha'],zone=z,physical_authority=False)
 if not eq(prepared['scope'],asdict(scope)) or prepared['status']!='prepared_full_conditional' or z not in prepared['requested']:
  return stamp(dict(base,status='refused_stage_scope',tonic=None,units=0))
 if current is None:return stamp(dict(base,status='missing_actual_current_comparator',tonic=None,units=0))
 check_pre(current,scope,z);r=prepared['rows'][z]
 if r is None or not r['verified'] or not eq(current,r['pre']):
  return stamp(dict(base,status='changed_current_comparator_or_input',tonic=None,units=0))
 if not chem_safe(current['chem'],scope,z,prepared['shared']['chemistry_mode']):
  return stamp(dict(base,status='current_chemistry_refusal',tonic=None,units=0))
 local=prepared['joint']['local'][z];require(local['ready'],'full local conditional subset')
 return stamp(dict(base,status='conditional_tonic_for_current_native_preview',current_sha=current['sha'],tonic=local['tonic'],units=local['cost_units']))

def after_apply(prepared,approval,actual_tonic,actual_spike,actual_gap):
 """Actual P.step output; charge represented units even on mismatch.
 This validates local membrane/tonic only, not current Mesh/branch authority.
 """
 verify_prepared(prepared);body(approval);require(approval['stage_sha']==prepared['sha'] and approval['status']=='conditional_tonic_for_current_native_preview' and approval['physical_authority'] is False,'current conditional local approval')
 z=approval['zone'];r=prepared['rows'][z];scope=Scope(**prepared['scope']);local=prepared['joint']['local'][z];limits=LocalLimits(**prepared['local_limits'][z])
 require(eq(approval,before_apply(prepared,scope,z,r['pre'])),'exact same staged before-call receipt')
 u=np.asarray(actual_tonic);s=np.asarray(actual_spike);g=np.asarray(actual_gap,dtype='f8');require(u.shape==s.shape==g.shape==(CELLS,) and u.dtype==np.float32 and s.dtype==np.bool_ and np.isfinite(u).all() and np.isfinite(g).all(),'actual local output geometry')
 e=unpack(r['pre']['eligible']);want=unpack(local['tonic']);mask=unpack(local['predicted_mask'])
 charges=[(F(float(v))-F(float(BASE)))*Q for v in u];total=sum(charges,F(0))
 safe=bool(all(q.denominator==1 and 0<=q<=limits.cell_extra_units and (ok or q==0) for q,ok in zip(charges,e)) and total<=limits.call_extra_units and total<=prepared['joint']['remaining_units'])
 dose=bool(np.array_equal(u,want));mask_exact=bool(np.array_equal(s,mask) and np.array_equal(s,e&(g>0)))
 guarded=bool(np.all(g[e&mask]>GUARD) and np.all(g[e&~mask]<=-GUARD))
 zero_gap=bool(approval['units']>0 or np.array_equal(g,unpack(r['pre']['gap'])))
 verified=bool(safe and dose and mask_exact and (guarded if approval['units']>0 else zero_gap) and total==approval['units'])
 return stamp(dict(stage_sha=prepared['sha'],approval_sha=approval['sha'],zone=z,status='actual_local_verified' if verified else 'actual_local_refusal',actual_tonic=pack(u),actual_spike=pack(s),actual_gap=pack(g),actual_units=int(total) if total.denominator==1 else None,safe=safe,dose_exact=dose,mask_exact=mask_exact,guarded=guarded,physical_authority=False))

def actual_local_group(prepared,after_rows):
 """Whole staged local gate only. No Mesh or branch claim here."""
 verify_prepared(prepared);scope=Scope(**prepared['scope']);require(len(after_rows)==scope.n_zones,'actual per-zone output slots')
 total=0;complete=True;ok=prepared['status']=='prepared_full_conditional';conditions=[]
 for z,r in enumerate(after_rows):
  if z not in prepared['requested']:
   require(r is None,'unrequested tonic action');conditions.append(None);continue
  if r is None:ok=False;complete=False;conditions.append(False);continue
  body(r);require(r['stage_sha']==prepared['sha'] and r['zone']==z and r['physical_authority'] is False,'same staged actual local output')
  approval=before_apply(prepared,scope,z,prepared['rows'][z]['pre']);replay=after_apply(prepared,approval,unpack(r['actual_tonic']),unpack(r['actual_spike']),unpack(r['actual_gap']))
  require(eq(replay,r),'actual staged local output replay')
  if r['actual_units'] is None:ok=False;complete=False
  else:total+=r['actual_units']
  q=r['status']=='actual_local_verified';ok=ok and q;conditions.append(q)
 ok=bool(ok and complete and total==prepared['joint']['selected_units'] and total<=prepared['joint']['remaining_units'])
 return stamp(dict(stage_sha=prepared['sha'],verified=ok,actual_units=total if complete else None,known_units=total,conditions=conditions,physical_authority=False,status='conditional_actual_local_group_only' if ok else 'actual_local_group_refusal'))

def exact_lazy(specs,evaluate):
 """Generalized outer exact-optimistic current candidate ordering.
 Qualification supplied only by actual candidate preview. Nominal branch
 mass fixed; tonic lower bound zero; deterministic subset tie.
 """
 ordered=sorted(specs,key=lambda s:(-len(s['subset']),F(*s['mass']),tuple(s['subset'])))
 require(len({tuple(x['subset']) for x in ordered})==len(ordered),'unique predeclared current subset candidates')
 best=None;key=None;tested=[];skipped=[]
 for x in ordered:
  ss=tuple(x['subset']);require(ss==tuple(sorted(set(ss))) and 1<=len(ss)<=4 and all(type(z) is int and 0<=z<4 for z in ss),'explicit N4 current subset')
  mass=F(*x['mass']);require(mass>0,'nominal positive branch mass');lb=(-len(ss),mass,0,ss)
  if key is not None and lb>=key:skipped.append(dict(subset=ss,lower=[lb[0],(mass.numerator,mass.denominator),0,ss],reason='dominated_actual_qualified_lower_bound'));continue
  r=evaluate(x);require(tuple(r['subset'])==ss and r['status'] in ('qualified','refused'),'actual current preview candidate')
  tested.append(ss)
  if r['status']=='qualified':
   require(F(*r['cost_branch'])==mass and type(r['cost_tonic']) is int and r['cost_tonic']>=0,'exact qualified actual branch and nonnegative tonic cost')
   k=(-len(ss),mass,r['cost_tonic'],ss)
   if key is None or k<key:key=k;best=r
 return best,dict(tested=tested,skipped=skipped)
