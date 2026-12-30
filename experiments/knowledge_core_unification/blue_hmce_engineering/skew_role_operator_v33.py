"""V33 shared skew-orthogonal role operator: reversible internal binding.
Inspired by compositional role-filler products, not a decoder or native output.
A fixed 64D complex structure is an isometry; adaptive polar of a bounded
skew low-rank source-only perturbation retains exact identity geometry.
"""
from __future__ import annotations
import math
import numpy as np
from local_identity_geometry_v29 import Registry,Observation,project,unit,xsha,ROLES,ANGLE,PROJECTION
from typed_geometry import require,canon,sha
MODES=('fixed','adaptive_hypothesis','deranged','active')
ETA=.25

def base_operator():
 p=np.random.default_rng(3301).permutation(64);j=np.zeros((64,64),dtype=np.float64)
 for a,b in zip(p[::2],p[1::2]):j[b,a]=1;j[a,b]=-1
 return j

def geometry_check(j):
 skew=float(np.max(np.abs(j+j.T)));orth=float(np.max(np.abs(j.T@j-np.eye(64))));square=float(np.max(np.abs(j@j+np.eye(64))));require(max(skew,orth,square)<1e-10,'exact skew-orthogonal complex structure');return dict(skew_error=skew,orthogonal_error=orth,square_error=square)

def polar_skew(j,aa,dd):
 # C is skew and rank <= 2*N observed identity pairs. ETA bounded so
 # polar input nonsingular (||C||2 <= 2 before scaling), no target API.
 c=(dd.T@aa-aa.T@dd)/len(aa);require(np.max(np.abs(c+c.T))<1e-12 and np.linalg.norm(c,ord=2)<=2+1e-12,'bounded skew source residual');m=j+ETA*c;u,s,v=np.linalg.svd(m,full_matrices=False);require(float(s.min())>=.5-1e-12,'nonsingular polar lower bound');a=u@v;g=geometry_check(a);return a,dict(**g,perturbation_rank=int(np.linalg.matrix_rank(c,tol=1e-10)),perturbation_norm=float(np.linalg.norm(c,ord=2)),min_singular=float(s.min()),operator_sha=xsha(a))

class OperatorChart:
 def __init__(self,reg):
  require(type(reg)is Registry,'exact observed literal registry');self.reg=reg;self.fixed=base_operator();geometry_check(self.fixed);self.adaptive=self.fixed.copy();self.deranged=self.fixed.copy();self.qualification=None;self._fit_sources=frozenset();self._cal_sources=frozenset()
 def contrasts(self,rows,split):
  g={};seen=set();src=set()
  for o in rows:
   require(type(o)is Observation and o.split==split and self.reg.slot(o.ref)is not None and o.occurrence not in seen,'exact source observation split and occurrence');seen.add(o.occurrence);src.add(o.source_sha);g.setdefault(o.ref,{}).setdefault(o.role,[]).append(o.vector)
  refs=sorted(g);require(len(refs)>=2 and all(set(g[ref])==set(ROLES)for ref in refs),'complete observed source role pairs');a=np.stack([self.reg.identity(r)for r in refs]);d=np.stack([project(np.mean(g[r]['sender'],axis=0)-np.mean(g[r]['recipient'],axis=0),self.reg.identity(r))for r in refs]);return refs,a,d,src
 def fit(self,fit,cal):
  require(self.qualification is None,'one frozen FIT/CAL operator');fr,a,d,fs=self.contrasts(fit,'fit');cr,b,e,cs=self.contrasts(cal,'cal');require(not set(fr)&set(cr)and not fs&cs,'independent CAL identity/source groups');self.adaptive,ar=polar_skew(self.fixed,a,d);self.deranged,dr=polar_skew(self.fixed,a,np.roll(d,1,axis=0));self._fit_sources=frozenset(fs);self._cal_sources=frozenset(cs)
  def alg(a,d,j):return dict(alignment=[float(x@(j@y))for x,y in zip(d,a)])
  check={name:alg(b,e,j)['alignment']for name,j in [('fixed',self.fixed),('adaptive',self.adaptive),('deranged',self.deranged)]};qualified=all(x>=y+.01 and x>=z+.01 for x,y,z in zip(check['adaptive'],check['fixed'],check['deranged']));self.qualification=dict(qualified=bool(qualified),active='adaptive'if qualified else 'fixed',fit_refs=fr,cal_refs=cr,fit_source_count=len(fs),cal_source_count=len(cs),fit_source_sha=sha(canon(sorted(fs))),cal_source_sha=sha(canon(sorted(cs))),fit_alignment={name:alg(a,d,j)['alignment']for name,j in [('fixed',self.fixed),('adaptive',self.adaptive),('deranged',self.deranged)]},cal_alignment=check,fixed_operator_sha=xsha(self.fixed),adaptive=ar,deranged=dr,parameters=dict(fixed_pairs=32,fixed_signed_nonzero=64,adaptive_dense=4096,deranged_dense=4096,actual_source_fit_pairs=len(fr),residual_rank_upper=2*len(fr)));return self.qualification
 def matrix(self,mode):
  require(mode in MODES,'fixed chart mode');return self.fixed if mode=='fixed'or mode=='active'and (self.qualification is None or not self.qualification['qualified'])else self.adaptive if mode in ('active','adaptive_hypothesis')else self.deranged
 def direction(self,ref,role,mode):
  require(role in ROLES,'exact observed requested role');a=self.reg.identity(ref)
  if a is None:return None
  j=self.matrix(mode);b=j@a;d=math.sqrt(PROJECTION)*a+(1 if role=='sender'else -1)*math.sqrt(1-PROJECTION)*b;require(abs(float(d@a)-math.sqrt(PROJECTION))<1e-10 and abs(np.linalg.norm(d)-1)<1e-10,'native-independent identity anchor projection');return d
 def unbind_internal(self,h,role,mode):
  # Inverse of the internal role rotation only. Not a decoding claim for a
  # native transported q, and not a token/fact lookup.
  require(role in ROLES,'observed role');j=self.matrix(mode);return math.sqrt(PROJECTION)*h-(1 if role=='sender'else -1)*math.sqrt(1-PROJECTION)*(j@h)
 def transport(self,q,ref,role,mode):
  q=np.asarray(q);require(q.shape==(64,)and q.dtype==np.dtype('float32')and np.isfinite(q).all(),'exact native64 interface');h=self.direction(ref,role,mode)
  if h is None or np.linalg.norm(q)<=1e-12:return q.copy(),dict(status='stock_unknown_or_zero',angle=0.)
  a=unit(q);t=project(h,a);n=float(np.linalg.norm(q.astype(np.float64)));y=(n*(math.cos(ANGLE)*a+math.sin(ANGLE)*t)).astype('<f4');rel=float(np.linalg.norm(y.astype(np.float64))/n);angle=float(np.arccos(np.clip(unit(y)@a,-1,1)));require(abs(rel-1)<2e-6 and abs(angle-ANGLE)<2e-6,'matched actual source norm/angle');return y,dict(status='transported',angle=angle,norm_ratio=rel,identity_anchor_sha=xsha(self.reg.identity(ref)),operator_sha=xsha(self.matrix(mode)),mode=mode)
 def held_alignment(self,held):
  require(self.qualification is not None,'frozen FIT/CAL first');refs,a,d,src=self.contrasts(held,'heldout');require(not set(refs)&set(self.qualification['fit_refs']+self.qualification['cal_refs'])and not src&(self._fit_sources|self._cal_sources),'independent held literal sources');o={name:[float(x@(j@y))for x,y in zip(d,a)]for name,j in [('fixed',self.fixed),('adaptive',self.adaptive),('deranged',self.deranged)]};strict=all(x>=y+.01 and x>=z+.01 for x,y,z in zip(o['adaptive'],o['fixed'],o['deranged']));return dict(refs=refs,alignment=o,held_gate=bool(strict),qualified=bool(strict and self.qualification['qualified']))
