"""Conservative exact count-neutral search screening in deterministic ABI.
If no possible up OR no possible down anywhere in the admissible spherical
coordinate interval, nonzero count-neutral event changes are impossible.
Fails open to the full search outside monotonicity assumptions. No physical
threshold, current, tick or native weights changed.
"""
from __future__ import annotations
import math,time
import numpy as np
import torch
from causal_swap_search import events,local_choices,ANGLES,K
from factorized_prediction import Kernel
from blue_contact_native.upstream.native_adapter import array,digest
from contact_readout import centered_unit

def monotone(kernel):
 p=kernel.pre;v=(kernel.g_l,kernel.gd,kernel.ga,kernel.cm,kernel.dt,kernel.rise,kernel.tau,kernel.a1,kernel.bg,kernel.pr)
 # Positive passive channel, nonnegative recurrent basal. Native nonnegative
 # feedforward clamp plus nonnegative recurrence imply nonnegative basal.
 return bool(all(np.isfinite(v)) and all(x>0 for x in v[:7]) and all(x>=0 for x in v[7:]) and torch.isfinite(p.g_rec).all() and (p.g_rec>=0).all() and torch.isfinite(p.g_ampa).all())

def screen(pre,g):
 k=Kernel(pre);x=array(g).reshape(-1).astype(float);u=centered_unit(x);rho=np.linalg.norm(x-x.mean());b=x.mean();n=len(x)
 if not monotone(k):return False,None,None,None,'nonmonotone_domain'
 p=np.sqrt(np.maximum(0.,1.-1./n-u*u));lo=x.copy();hi=x.copy()
 for a in ANGLES:
    lo=np.minimum(lo,b+rho*(u*math.cos(a)-p*math.sin(a)));hi=np.maximum(hi,b+rho*(u*math.cos(a)+p*math.sin(a)))
 # Round outwards: conservatively expand bounds for FP32 cast and native
 # arithmetic to avoid screen false negatives near a coordinate threshold.
 lo=np.maximum(0.,lo-2e-6);hi=np.minimum(8.,hi+2e-6)
 z=torch.as_tensor(np.asarray([x,lo,hi]),dtype=g.dtype,device=g.device);ev,m=events(k,z);ev=array(ev).astype(bool);m=array(m);s0,sl,sh=ev
 if np.any(sl&~s0) or np.any(s0&~sh):return False,None,None,None,'monotonicity_violation'
 up=(~s0)&sh;down=s0&~sl
 return bool(not up.any() or not down.any()),s0,m[0],(int(up.sum()),int(down.sum())),'monotonic_bound'

def screened(pre,g,source,seed,mode):
 start=time.perf_counter_ns();skip,e,m,reach,why=screen(pre,g)
 if not skip:
    a,b,ea,eb,ma,mb,rr,ns=local_choices(pre,g,source,seed,mode)
    for r in rr:r.update(screen_skipped=False,screen_reason=why,screen_reach=reach,screen_evals=3 if reach is not None else 0)
    return a,b,ea,eb,ma,mb,rr,time.perf_counter_ns()-start
 x=array(g).reshape(-1).copy();count=int(e.sum());h=digest(e);r=dict(index=0,angle=0.,score=0.,base_count=count,predicted_count=count,predicted_event_sha=h,base_event_sha=h,predicted_bits=0,valid_proposals=None,unique_proposals=None,sum_error=0.,l2_error=0.,screen_skipped=True,screen_reason=why,screen_reach=reach,screen_evals=3)
 return x,x.copy(),e,e.copy(),m,m.copy(),[r.copy(),r.copy()],time.perf_counter_ns()-start
