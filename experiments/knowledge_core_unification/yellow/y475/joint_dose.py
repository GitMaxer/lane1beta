"""Exact joint physically representable FP32 per-slot dose across causal arms.
New preregistered envelope: absolute 2^-20 and relative .002 per positive
increment, at most 2^-20 departure of common mass from planned mass. This
is not the old fixed-total/16-ULP contract; both are separately reported.
No output or teacher information. A changed actual base must be refused.
"""
from fractions import Fraction
from hashlib import sha256
import numpy as np
ABS=2.**-20;REL=.002;NEIGHBORS=16;STATE_LIMIT=100000
UNIT=1<<149

def units(v):
 n,d=float(v).as_integer_ratio();assert UNIT%d==0;return n*(UNIT//d)

def mass(v):return sum(units(q) for q in np.asarray(v).ravel())

def rational(v):return str(Fraction(v,UNIT))

def qualified(x,d):return np.array_equal((x+d)-x,d)

def digest(x):
 a=np.ascontiguousarray(x);return sha256(str((a.shape,a.dtype.str)).encode()+a.tobytes()).hexdigest()

def options(x,q):
 """Enumerate exact attainable d near intended physical sum y=x+q.
 Both y-grid and q-grid neighbors are explored; bounded refusal ≠ infeasible
 outside this explicit finite candidate family.
 """
 if q<=0:return ((0,np.float32(0)),)
 c=np.float32(x+q);ys=[c];lo=hi=c;qs=[q];ql=qh=q
 for _ in range(NEIGHBORS):
  lo=np.nextafter(lo,np.float32(-np.inf));hi=np.nextafter(hi,np.float32(np.inf));ys.extend((lo,hi));ql=np.nextafter(ql,np.float32(0));qh=np.nextafter(qh,np.float32(np.inf));qs.extend((ql,qh))
 qs.extend(np.float32(y-x) for y in ys);bound=min(ABS,REL*float(q));target=units(q);out={}
 for d in qs:
  if not np.isfinite(d) or d<=0 or abs(float(d)-float(q))>bound or np.float32(np.float32(x+d)-x)!=d:continue
  off=units(d)-target;out[off]=np.float32(d)
 return tuple(sorted(out.items()))

def _panel(x,q):
 a=np.asarray(x);d=np.asarray(q)
 if a.dtype!=np.float32 or d.dtype!=np.float32 or a.size!=d.size or not np.isfinite(a).all() or not np.isfinite(d).all() or np.any(d<0):raise ValueError('finite actual FP32 base/configured dose')
 a=a.ravel();u=d.ravel();support=np.flatnonzero(u>0)
 if len(support)>14:raise ValueError('bounded positive physical support')
 dp={0:(0,(),())}
 for i in support:
  opts=options(a[i],u[i]);nxt={}
  for s,(cost,seq,values) in dp.items():
   for off,v in opts:
    key=s+off;c=(cost+off*off,seq+(off,),values+(v,));prior=nxt.get(key)
    if prior is None or c[:2]<prior[:2]:nxt[key]=c
    if len(nxt)>STATE_LIMIT:return None,'bounded_state_refusal'
  dp=nxt
  if not dp:return None,'no_coordinate_option_in_envelope'
 return (dp,support),'ok'

def joint_slot(bases,requested):
 """Return exact common-mass candidates; verify original planned masses equal.
 Optimize nearest total first, then summed exact squared perturbation; support
 must stay identical per arm. Returned base SHA binds observed input.
 """
 if not 2<=len(bases)==len(requested)<=6:raise ValueError('explicit matched arm list')
 xs=tuple(np.asarray(x) for x in bases);qs=tuple(np.asarray(q) for q in requested);panels=[];status=[]
 for x,q in zip(xs,qs):
  p,s=_panel(x,q);panels.append(p);status.append(s)
 target=mass(qs[0]);assert all(mass(q)==target for q in qs)
 base=[digest(x) for x in xs];request=[digest(q) for q in qs]
 meta=dict(status='refused',reason=None,base_sha=base,requested_sha=request,planned_mass=rational(target),common_mass=None,common_offset=None,abs_bound=ABS,relative_bound=REL,coordinate_neighborhood=NEIGHBORS,arm_status=status)
 if any(p is None for p in panels):meta['reason']='coordinate_or_state_refusal';return None,meta
 common=set.intersection(*(set(p[0]) for p in panels));common={off for off in common if abs(off)<=units(ABS)}
 if not common:meta['reason']='no_common_mass_within_envelope';return None,meta
 offset=min(common,key=lambda v:(abs(v),sum(p[0][v][0] for p in panels),v));out=[];errors=[]
 for x,q,(dp,support) in zip(xs,qs,panels,strict=True):
  _,_,vals=dp[offset];v=q.copy().ravel();v[support]=vals;v=v.reshape(q.shape)
  assert np.array_equal(v>0,q>0) and qualified(x.reshape(v.shape),v) and mass(v)==target+offset
  err=np.abs(v.astype('f8')-q.astype('f8'));assert np.all(err<=ABS) and np.all(err<=REL*q.astype('f8'));errors.append(float(err.max(initial=0.)));out.append(v)
 meta.update(status='exact',reason='planned_mass_exact' if offset==0 else 'nearest_common_mass',common_mass=rational(target+offset),common_offset=rational(offset),max_coordinate_error=errors,output_sha=[digest(v) for v in out],joint_options=len(common))
 return tuple(out),meta

def verify_base(x,q,meta,arm):
 if meta['status']!='exact' or digest(x)!=meta['base_sha'][arm] or digest(q)!=meta['output_sha'][arm] or not qualified(np.asarray(x).reshape(np.asarray(q).shape),q) or rational(mass(q))!=meta['common_mass']:raise ValueError('changed actual base/dose or unresolved common mass')
 return True
