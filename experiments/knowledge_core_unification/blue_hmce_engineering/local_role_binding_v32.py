"""V32 local role binding: identity-stable independently oriented role axes.
Detached engineering candidate, not native activation or response knowledge.
"""
from __future__ import annotations
import math,hashlib
from collections import defaultdict
import numpy as np
from local_identity_geometry_v29 import Registry,Observation,anchor,project,unit,xsha,ROLES,ANGLE,MIX,PROJECTION
from typed_geometry import require,canon,sha
MODES=('global_fixed','local_fixed','local_adaptive','local_deranged')
class LocalChart:
 def __init__(self,registry):
  require(type(registry)is Registry,'exact registry');self.registry=registry;self._global=anchor(('v29-role','sender_minus_recipient'));self.axes={};self.deranged={};self.fit_hash=None
 def base(self,ref,global_axis=False):
  a=self.registry.identity(ref);require(a is not None,'known supplied/admitted source identity');return project(self._global if global_axis else anchor(('v32-local-role',ref,'sender_minus_recipient')),a)
 def fit(self,rows):
  require(self.fit_hash is None,'one frozen actual source fit');g=defaultdict(lambda:defaultdict(list));seen=set();sources=set()
  for o in rows:
   require(type(o)is Observation and o.split=='fit'and self.registry.slot(o.ref)is not None and o.occurrence not in seen,'exact TRAIN source occurrence; no held learning');seen.add(o.occurrence);sources.add(o.source_sha);g[o.ref][o.role].append(o.vector)
  refs=sorted(g);require(len(refs)>=2 and all(set(x)==set(ROLES)for x in g.values()),'paired actual observed role refs');contrasts={r:np.mean(g[r]['sender'],axis=0)-np.mean(g[r]['recipient'],axis=0)for r in refs};axes={};deranged={}
  for i,r in enumerate(refs):
   a=self.registry.identity(r);base=self.base(r);v=project(contrasts[r],a);other=project(contrasts[refs[(i+1)%len(refs)]],a);axes[r]=unit((1-MIX)*base+MIX*v);deranged[r]=unit((1-MIX)*base+MIX*other);require(abs(axes[r]@a)<1e-10 and abs(deranged[r]@a)<1e-10,'role adaptation retained exact identity projection')
  self.axes=axes;self.deranged=deranged;self.fit_hash=sha(canon(dict(sources=sorted(sources),occurrences=sorted(seen),refs=refs,axes={k:xsha(v)for k,v in axes.items()},deranged={k:xsha(v)for k,v in deranged.items()})));return dict(fit_hash=self.fit_hash,source_count=len(sources),occurrence_count=len(seen),learned_axes=len(axes),parameters=64*len(axes),deranged_parameters=64*len(deranged),stable_identity=True)
 def direction(self,ref,role,mode):
  require(role in ROLES and mode in MODES,'fixed source role and chart policy');a=self.registry.identity(ref)
  if a is None:return None
  b=self.base(ref,mode=='global_fixed')if mode in ('global_fixed','local_fixed')else (self.axes if mode=='local_adaptive'else self.deranged).get(ref,self.base(ref));d=math.sqrt(PROJECTION)*a+(1 if role=='sender'else -1)*math.sqrt(1-PROJECTION)*b;require(abs(float(d@a)-math.sqrt(PROJECTION))<1e-10 and abs(np.linalg.norm(d)-1)<1e-10,'local abstract stable projection');return d
 def transport(self,q,ref,role,mode):
  q=np.asarray(q);require(q.shape==(64,)and q.dtype==np.dtype('float32')and np.isfinite(q).all(),'actual native64 interface');h=self.direction(ref,role,mode)
  if h is None or np.linalg.norm(q)<=1e-12:return q.copy(),dict(status='stock_unknown_or_zero',angle=0.)
  u=unit(q);t=project(h,u);n=float(np.linalg.norm(q.astype(np.float64)));y=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*t)).astype(np.float32);rel=float(np.linalg.norm(y.astype(np.float64))/n);angle=float(np.arccos(np.clip(unit(y)@u,-1,1)));require(abs(rel-1)<2e-6 and abs(angle-ANGLE)<2e-6,'same source norm/angle');return y,dict(status='transported',angle=angle,norm_ratio=rel,identity_anchor_sha=xsha(self.registry.identity(ref)),role_direction_sha=xsha(h),fit_hash=self.fit_hash,mode=mode)
