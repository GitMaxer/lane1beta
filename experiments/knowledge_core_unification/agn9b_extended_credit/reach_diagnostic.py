"""Scalar local first-order susceptibility diagnostic on completed FIT
receipts. Not a certificate of actual reachable spikes; native CAL is needed.
"""
import numpy as np
from pair_local import observed

def summarize_reach(pairs,zones):
 out=[]
 for z in range(zones):
  stats={k:0 for k in ('endpoints','open','slope','linear_reachable','rise_reachable','fall_reachable','role_events','role_consistent','role_open','role_slope','balanced_possible','sister_event_missing','sister_missing_reachable')};head=[];reach=[]
  for i in range(0,len(pairs),2):
   if i+1>=len(pairs) or pairs[i]['phase']!=pairs[i+1]['phase']:raise ValueError('paired provenance')
   v=[]
   for p in pairs[i:i+2]:
    if z not in p['zones']:v.append(None);continue
    a,b=p['zones'][z];t,spread,r=observed(a,b);v.append((t,(a,b)))
    for key,source in (('role_events','observed'),('role_consistent','consistent'),('role_open','opened'),('role_slope','nonzero_slope')):stats[key]+=r[source]
   for j,e in enumerate(v):
    if e is None:continue
    _,ends=e;peer=v[1-j]
    for k,r in enumerate(ends):
     m=np.asarray(r['margin']);s=np.asarray(r['slope']);o=np.asarray(r['open'],bool);sp=np.asarray(r['spikes'])!=0;Q=np.asarray(r['basis']);
     # Maximum local residual radius .55 and normalization of d+r.
     # Bound on conductance coordinate, then local (not global) derivative.
     n=float(r['radius'])*np.sin(float(r['angle']));proj=np.sqrt(np.clip(1.-np.sum(Q**2,axis=1),0.,1.));dy=n*(.55/np.sqrt(1+.55**2)*proj + (1.-1./np.sqrt(1+.55**2)))
     b=abs(s)*dy;valid=o&(abs(s)>1e-10)&((m>=0)==sp);rr=valid&(abs(m)<=b);stats['endpoints']+=1;stats['open']+=int(o.sum());stats['slope']+=int(valid.sum());stats['linear_reachable']+=int(rr.sum());stats['rise_reachable']+=int((rr&~sp).sum());stats['fall_reachable']+=int((rr&sp).sum());stats['balanced_possible']+=int(np.any(rr&~sp) and np.any(rr&sp))
     if np.any(valid):head.append(float(np.min(abs(m[valid]))));reach.append(float(np.max(b[valid])))
     if peer is not None:
      t=peer[0]*(1 if k==0 else -1);missing=((t>0)&~sp)|((t<0)&sp);stats['sister_event_missing']+=int(missing.sum());stats['sister_missing_reachable']+=int((missing&rr).sum())
  out.append(dict(zone=z,**stats,min_observed_headroom=min(head) if head else None,max_linear_reach=max(reach) if reach else None))
 return out
