"""Detached minimum nonnegative local tonic activation with exact dyadic guard.
Actual current Y434 comparator required; no source/answer, no physical ticks.
"""
from dataclasses import dataclass,asdict
from fractions import Fraction as F
from hashlib import sha256
import json,math
import numpy as np

Q=256;BASE=1.5;CAP=6.;GUARD=2e-4;GUARD_PAD=1e-10;N=128

def require(c,why):
 if not c:raise ValueError(why)
def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def pack(a):
 a=np.ascontiguousarray(a);b=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=b.hex(),sha=sha256(b).hexdigest())
def unpack(v):
 b=bytes.fromhex(v['data']);require(sha256(b).hexdigest()==v['sha'],'payload SHA');a=np.frombuffer(b,dtype=v['dtype']).reshape(v['shape']);require(np.isfinite(a).all(),'finite array');return a
def exact(x):return F(float(x))
def pair(x):return (x.numerator,x.denominator)
def unpair(x):return F(*x)
def units(x):
 a=exact(x)*Q;require(a.denominator==1,'exact dyadic tonic units');return int(a)

def check(gap,slope,eligible,spike):
 g=np.asarray(gap,dtype='f8');k=np.asarray(slope,dtype='f8');e=np.asarray(eligible);s=np.asarray(spike)
 require(g.shape==k.shape==e.shape==s.shape==(N,) and e.dtype==s.dtype==np.bool_ and np.isfinite(g).all() and np.isfinite(k).all() and np.all(k[e]>0),'current finite local comparator')
 require(np.array_equal(s,e&(g>0)),'stock comparator mismatch');return g,k,e,s

@dataclass(frozen=True)
class Limits:
 min_spikes:int=1;max_spikes:int=3;per_cell_cap:float=CAP;per_call_extra:float=6.;cumulative_extra:float=24.
 def validate(self):
  require(type(self.min_spikes) is int and type(self.max_spikes) is int and 1<=self.min_spikes<=self.max_spikes<=8,'bounded few spikes')
  require(math.isfinite(self.per_cell_cap) and BASE<=self.per_cell_cap<=CAP and math.isfinite(self.per_call_extra) and math.isfinite(self.cumulative_extra) and 0<=self.per_call_extra<=self.cumulative_extra,'bounded nonnegative tonic budget')
  for x in (self.per_cell_cap,self.per_call_extra,self.cumulative_extra):units(x)


def safe_chem(chem,*,tick,zone):
 # Current actual chemistry receipt, never inferred from desired route.
 require(type(tick) is int and type(zone) is int and zone in (0,1) and chem['tick']==tick,'current chemistry clock')
 atp=np.asarray(chem['atp'],dtype='f8');ado=np.asarray(chem['ado'],dtype='f8');global_ado=float(chem['global_ado']);require(atp.shape==ado.shape==(2,) and np.isfinite(atp).all() and np.isfinite(ado).all() and math.isfinite(global_ado) and np.all(atp>=0) and np.all(ado>=0) and global_ado>=0,'finite current chemistry')
 return bool(chem['phase']=='awake' and np.min(atp)>=.25 and max(float(np.max(ado)),global_ado)<=.75)


def _mask_exact(g,k,e,n):
 guard=exact(GUARD)+exact(GUARD_PAD);m=[];marg=[];ok=True
 for i in range(N):
  a=exact(g[i])+exact(k[i])*F(int(n[i]),Q);marg.append(float(a));on=bool(e[i] and a>0);m.append(on)
  if e[i] and ((on and a<=guard) or (not on and a> -guard)):ok=False
 return np.asarray(m,dtype=bool),np.asarray(marg,dtype='f8'),ok


def _minimum(g,k,e,limits,remaining_units):
 guard=exact(GUARD)+exact(GUARD_PAD);maxsteps=units(limits.per_cell_cap)-units(BASE);costs={};mandatory=[]
 for i in np.flatnonzero(e):
  gap=exact(g[i]);slope=exact(k[i]);q=(guard-gap)*Q/slope;n=max(1,q.numerator//q.denominator+1)
  if gap>-guard:mandatory.append(int(i)) # nonnegative action cannot make baseline off satisfy robust guard
  if n<=maxsteps:costs[int(i)]=n
 if any(i not in costs for i in mandatory):return None,mandatory,costs,'mandatory_unreachable'
 if len(mandatory)>limits.max_spikes:return None,mandatory,costs,'too_many_near_threshold_cells'
 target=max(limits.min_spikes,len(mandatory));free=sorted((v,i) for i,v in costs.items() if i not in set(mandatory));need=target-len(mandatory)
 if len(free)<need:return None,mandatory,costs,'insufficient_reachable_eligible'
 selected=sorted(mandatory+[i for _,i in free[:need]]);n=np.zeros(N,dtype='i8')
 for i in selected:n[i]=costs[i]
 budget=min(units(limits.per_call_extra),remaining_units)
 if int(n.sum())>budget:return None,mandatory,costs,'tonic_budget_refusal'
 return n,mandatory,costs,'minimum_exact'


def _sham(n,e,g,k,*,zone):
 """Fixed within-eligible cyclic permutation, never disabled cells.
 Not a second optimization or cross-arm information. Exact same increment
 multiset/L1, resulting comparator mask may differ or be all-zero.
 """
 ids=np.flatnonzero(e);u=np.zeros_like(n)
 if len(ids)<2:return n.copy(),False
 shift=1+zone # deterministic source-free rotation in actual eligible order
 u[ids]=np.roll(n[ids],shift%len(ids));return u,not np.array_equal(n,u)


def plan(gap,slope,eligible,stock_spike,*,chem,tick,zone,limits=Limits(),spent_units=0,mode='active'):
 limits.validate();g,k,e,s=check(gap,slope,eligible,stock_spike);require(mode in ('active','sham','stock') and type(spent_units) is int and 0<=spent_units<=units(limits.cumulative_extra),'fixed mode/cumulative budget')
 safe=safe_chem(chem,tick=tick,zone=zone);remaining=units(limits.cumulative_extra)-spent_units;zero=np.zeros(N,dtype='i8');n=zero;mandatory=[];costs={};status='stock';reason='stock_existing_spikes' if s.any() else 'stock_control';contrast=False;active_reference=None
 if not safe:status='refused';reason='chemical_refusal'
 elif mode!='stock' and not s.any():
  u,mandatory,costs,why=_minimum(g,k,e,limits,remaining);reason=why
  if u is None:status='refused'
  else:
   active_reference=tuple(map(int,u));n=u;status='active_planned';contrast=True
   if mode=='sham':
    n,contrast=_sham(u,e,g,k,zone=zone);status='sham_planned';reason='fixed_eligible_permutation' if contrast else 'no_sham_contrast'
   mask,actual,guarded=_mask_exact(g,k,e,n)
   if not guarded:status='refused';reason='post_permutation_guard_refusal' if mode=='sham' else 'numeric_guard_refusal';n=zero;contrast=False
   elif mode=='active' and not limits.min_spikes<=int(mask.sum())<=limits.max_spikes:status='refused';reason='target_count_refusal';n=zero;contrast=False
 # Baseline on refusal remains stock: exact stock comparator, no synthetic
 # negative guard claim when some stock off gaps are within guard.
 mask,actual,guarded=_mask_exact(g,k,e,n);tonic=(BASE+n.astype('f8')/Q).astype('f4');require(np.array_equal((tonic.astype('f8')-BASE)*Q,n) and np.all(n[~e]==0) and np.all(n>=0),'represented nonnegative tonic')
 mass=int(n.sum());require(mass<=remaining and mass<=units(limits.per_call_extra),'actual tonic budget')
 data=dict(mode=mode,status=status,reason=reason,tick=tick,zone=zone,chem=chem,limits=asdict(limits),spent_before_units=spent_units,stock_count=int(s.sum()),gap=pack(g),slope=pack(k),eligible=pack(e),stock_spike=pack(s),mandatory=mandatory,reachable_costs=[[i,v] for i,v in sorted(costs.items())],active_reference=active_reference,steps=pack(n),tonic=pack(tonic),predicted_mask=pack(mask),predicted_gap=pack(actual),guarded=guarded,contrast=contrast,extra_units=mass,spent_after_units=spent_units+mass);return dict(data,sha=digest(data))


def verify(receipt):
 require(receipt['sha']==digest({k:v for k,v in receipt.items() if k!='sha'}),'tonic receipt SHA')
 p=plan(unpack(receipt['gap']),unpack(receipt['slope']),unpack(receipt['eligible']),unpack(receipt['stock_spike']),chem=receipt['chem'],tick=receipt['tick'],zone=receipt['zone'],limits=Limits(**receipt['limits']),spent_units=receipt['spent_before_units'],mode=receipt['mode']);require(digest(p)==digest(receipt),'deterministic minimum tonic replay');return True


def after_local(receipt,actual_tonic,actual_spike,actual_gap):
 """Actual P.step output only, not a local clone result. Dose charged even
 when mask or native margin diverges. No branch qualification here."""
 verify(receipt);u=np.asarray(actual_tonic);s=np.asarray(actual_spike);g=np.asarray(actual_gap,dtype='f8');want=unpack(receipt['tonic']);e=unpack(receipt['eligible']);pred=unpack(receipt['predicted_mask']);require(u.shape==s.shape==g.shape==(N,) and u.dtype==np.float32 and s.dtype==np.bool_ and np.isfinite(g).all(),'actual local output receipt')
 dose_exact=np.array_equal(u,want);mask_exact=np.array_equal(s,pred) and np.array_equal(s,e&(g>0));guard_exact=bool(np.all(g[e&pred]>GUARD) and np.all(g[e&~pred]<=-GUARD));active=receipt['extra_units']>0
 require(np.isfinite(u).all(),'finite actual tonic');actual_extra=sum((exact(v)-exact(BASE) for v in u),F(0));grid=actual_extra*Q;percell=[(exact(v)-exact(BASE))*Q for v in u];limits=Limits(**receipt['limits']);safe_dose=bool(all(q.denominator==1 and 0<=q<=units(limits.per_cell_cap)-units(BASE) for q in percell) and all(q==0 for q,eligible in zip(percell,e) if not eligible) and actual_extra<=exact(limits.per_call_extra) and actual_extra<=F(units(limits.cumulative_extra)-receipt['spent_before_units'],Q))
 status=('active_verified' if receipt['mode']=='active' else 'sham_verified') if active and dose_exact and safe_dose and mask_exact and guard_exact else ('stock_verified' if not active and dose_exact and safe_dose and mask_exact else 'native_local_refusal')
 data=dict(plan_sha=receipt['sha'],tick=receipt['tick'],zone=receipt['zone'],actual_tonic=pack(u),actual_spike=pack(s),actual_gap=pack(g),dose_exact=bool(dose_exact),safe_actual_dose=safe_dose,mask_exact=bool(mask_exact),guard_exact=guard_exact,status=status,actual_extra=pair(actual_extra),actual_extra_units=int(grid) if grid.denominator==1 else None,actual_count=int(s.sum()));return dict(data,sha=digest(data))

def admit_current(receipt,local,frame,*,branch_observed,branch_expected,branch_tol=2e-5):
    """No route/field claim from local spike alone. Actual current native own
    spike+Mesh and independently measured branch inverse must both qualify."""
    require(local['sha']==digest({k:v for k,v in local.items() if k!='sha'}) and local['plan_sha']==receipt['sha'] and frame['tick']==receipt['tick'],'actual current local/frame identity')
    z=receipt['zone'];sp=unpack(frame['spikes']);src=unpack(frame['source']);require(sp.shape==(2,1,N),'actual spike geometry')
    # Native frame own spikes must agree with local output, not merely count.
    local_mask=unpack(local['actual_spike']);own=np.asarray(sp[z]).reshape(-1)>0;match=np.array_equal(local_mask,own)
    ev=bool(z in frame['active'] and own.any() and (src==z).any())
    branch_ok=False;error=None
    if branch_observed is not None and branch_expected is not None:
        a=np.asarray(branch_observed,dtype='f8');b=np.asarray(branch_expected,dtype='f8');require(a.shape==b.shape and a.ndim==1 and a.size>0 and np.isfinite(a).all() and np.isfinite(b).all() and math.isfinite(branch_tol) and branch_tol>0,'finite branch inverse witness');error=float(np.max(abs(a-b),initial=0));branch_ok=bool(np.all(b>=0) and np.any(b>0) and error<=branch_tol)
    ok=bool(receipt['reason']!='chemical_refusal' and local['status'] in ('active_verified','sham_verified','stock_verified') and match and ev and branch_ok)
    return dict(status='current_event_branch_qualified' if ok else 'refused',local_status=local['status'],local_frame_mask_match=match,current_event=ev,branch_match=branch_ok,branch_error=error)

def current_plan(pool,args,kwargs,*,chem,tick,zone,limits=Limits(),spent_units=0,mode='active',predict_fn=None):
    """Optional native-call adapter; caller owns actual P.step and clone hook.
    Uses prior Y434 current local comparator, no additional host tick."""
    if predict_fn is None:
        from experiments.knowledge_core_unification.yellow.y434.calibration import predict as predict_fn
    g,k,e,s=predict_fn(pool,args,kwargs)
    return plan(g,k,e,s,chem=chem,tick=tick,zone=zone,limits=limits,spent_units=spent_units,mode=mode)

def compare_strict(a,b):
    """Post-hoc all-attempt pair audit, not a causal allocation or selector.
    Each row explicit plan/local and actual branch base/dose receipts."""
    rows=[];N=max(len(a),len(b))
    for i in range(N):
        if i>=len(a) or i>=len(b):rows.append(dict(matched=False,reason='missing_peer_call'));continue
        x,y=a[i],b[i];p,q=x['plan'],y['plan'];l,r=x['local'],y['local'];verify(p);verify(q);require(digest(after_local(p,unpack(l['actual_tonic']),unpack(l['actual_spike']),unpack(l['actual_gap'])))==digest(l) and digest(after_local(q,unpack(r['actual_tonic']),unpack(r['actual_spike']),unpack(r['actual_gap'])))==digest(r),'actual local receipt replay');same_call=(p['tick'],p['zone'])==(q['tick'],q['zone']);same_pre=all(p[k]==q[k] for k in ('gap','slope','eligible','stock_spike')) and p['chem']==q['chem']
        la=unpack(l['actual_tonic']);lb=unpack(r['actual_tonic']);same_mass=l['actual_extra']==r['actual_extra'];same_multiset=np.array_equal(np.sort(la),np.sort(lb));pin=x.get('branch_base_sha');branch_base=isinstance(pin,str) and len(pin)==64 and all(v in '0123456789abcdef' for v in pin) and pin==y.get('branch_base_sha');branch_dose=x.get('branch_dose') is not None and y.get('branch_dose') is not None and unpair(x['branch_dose'])==unpair(y['branch_dose']);contrast=not np.array_equal(la,lb)
        matched=bool(same_call and same_pre and same_mass and same_multiset and branch_base and branch_dose and l['safe_actual_dose'] and r['safe_actual_dose'])
        rows.append(dict(tick=p['tick'],zone=p['zone'],same_call=same_call,same_pre=same_pre,same_tonic_mass=same_mass,same_tonic_multiset=same_multiset,same_branch_base=branch_base,same_branch_dose=branch_dose,tonic_contrast=contrast,matched=matched))
    return dict(strict=bool(rows and all(z['matched'] for z in rows)),n=N,matched=sum(z['matched'] for z in rows),contrasting_matched=sum(z['matched'] and z.get('tonic_contrast',False) for z in rows),checks=rows)
