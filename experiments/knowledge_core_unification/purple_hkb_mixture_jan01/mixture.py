"""Proposal-only score, full eligible pair enumeration, source-only comparator."""
import itertools,math
import numpy as np
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.content_search import distance
from uncertainty import _vector

def flat(owner,location,role,limit=64):
 prefix=(*location,'sense',role);target='patient' if role=='agent' else 'agent';keys=set()
 # Independent live Atlas incidence enumeration, indexed vs exhaustive source.
 for pin,row in owner._active.values():
  if not owner._atlas.current(owner._owner,pin):raise ValueError('stale pin')
  keys.update(k+(target,) for k in owner._keys(row) if k[:5]==prefix)
 if len(keys)>2*limit:raise ValueError('budget')
 out={};support={}
 for k in sorted(keys):
  q=_probe(k);facts=factual(owner,q);a=facts.evidence;b=owner.read(q.wire(),exhaustive=True)
  fields=('status','identity','anchor','events','groups','pins','intervals','facets')
  if any(getattr(a,f)!=getattr(b,f) for f in fields):raise ValueError('source interference')
  if facts.paired.rows:
   out[k]=facts.paired;support[k]=len(set(a.groups))
 if len(out)>limit:raise ValueError('budget')
 return out,support

def packed(cue,store):
 q=np.array([_vector(l,p) for i,l,p in cue.rows]);keys=[];scores=[];vecs=[];masks=[]
 for k,f in sorted(store.items()):
  s,c,_=distance(cue,f)
  if s is None or c<.5:continue
  mp={i:_vector(l,p) for i,l,p in f.rows};mask=np.array([i in mp for i,l,p in cue.rows]);x=np.array([mp.get(i,np.zeros(q.shape[1])) for i,l,p in cue.rows])
  keys.append(k);scores.append(s);vecs.append(x);masks.append(mask)
 return q,keys,np.array(scores),np.array(vecs),np.array(masks)

def features(cue,store,rival,support):
 if not cue.rows:return {'status':'unknown'}
 q,keys,s,x,mask=packed(cue,store)
 if not keys:return {'status':'unknown'}
 n=len(q);order=np.argsort(s,kind='stable');a=order[0];margin=float(s[order[1]]-s[a]) if len(order)>1 else 1.
 # Selective metrics: absolute gain, relative to strongest singleton, and
 # consistent alpha/gain across two predetermined facet partitions. Pair-fit
 # scores use equal geometry, identical mask and complete enumerated candidates.
 abs_best=rel_best=joint_best=0.;abs_pair=rel_pair=joint_pair=None
 for i,j in itertools.combinations(range(len(keys)),2):
  ov=mask[i]&mask[j];cnt=int(ov.sum())
  if cnt<max(3,math.ceil(.75*n)):continue
  p=x[i,ov];b=x[j,ov];y=q[ov];v=p-b;delta=float(np.sum(v*v));spread=delta/cnt
  if spread<.002:continue
  al=float(np.sum((y-b)*v)/delta)
  if not .12<=al<=.88:continue
  err=lambda A:float(np.mean(np.sum((y-A)**2,axis=1)))
  best=min(err(p),err(b));fit=err(al*p+(1-al)*b);gain=best-fit
  if gain<=0 or fit+1.-cnt/n>float(s[a])+1e-10:continue
  rel=gain/max(best,1e-12);rec=(keys[i],keys[j],al,gain,rel,fit,spread,cnt)
  if gain>abs_best:abs_best=gain;abs_pair=rec
  if rel>rel_best:rel_best=rel;rel_pair=rec
  # Joint evidence in independent predetermined alternating facet subsets.
  # Not independent samples; require each subset supports the same composition.
  idx=np.flatnonzero(ov);subscores=[];alphas=[]
  for parity in (0,1):
   z=(idx%2)==parity
   if z.sum()<2:break
   vv=v[z];yy=y[z];bb=b[z];pp=p[z];dd=float(np.sum(vv*vv))
   if dd/max(1,z.sum())<.002:break
   aa=float(np.sum((yy-bb)*vv)/dd)
   if not .08<=aa<=.92:break
   d1=float(np.mean(np.sum((yy-pp)**2,axis=1)));d2=float(np.mean(np.sum((yy-bb)**2,axis=1)));mi=float(np.mean(np.sum((yy-(aa*pp+(1-aa)*bb))**2,axis=1)))
   sg=max(0.,min(d1,d2)-mi);subscores.append(sg/max(min(d1,d2),1e-12));alphas.append(aa)
  if len(subscores)==2 and abs(alphas[0]-alphas[1])<=.20:
   # Absolute evidence for BOTH factors and cross-facet agreement.
   joint=min(subscores)*max(0.,1.-abs(alphas[0]-alphas[1])/.20)
   if joint>joint_best:joint_best=joint;joint_pair=(*rec,*alphas,*subscores)
 _,rkeys,rs,_,_=packed(cue,rival)
 rbest=float(min(rs)) if len(rs) else 1.;ctx_gap=rbest-float(s[a])
 return dict(status='scored',best=keys[a],score=float(s[a]),margin=margin,coverage=float(mask[a].mean()),support=support[keys[a]],abs=abs_best,rel=rel_best,joint=joint_best,ctx_gap=ctx_gap,abs_pair=abs_pair,rel_pair=rel_pair,joint_pair=joint_pair,eligible=len(keys))
