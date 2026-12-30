"""Append-only, evidence-qualified wider typed local property geometry.
No native output/teacher, no modification of V21. This controlled source-side
candidate separates category-schema expansion from cross-space operator
qualification; native64 is byte-preserved until a separate physical test.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import Counter
from itertools import product
import base64,copy,math
import numpy as np
from bridge_lifecycle_v21 import Registry,FIELDS,CONTEXTS,SPLITS
from crossed_v7 import Source,parse,pair_group
from property_bridge_v7 import measurements
from typed_geometry import require,canon,sha,code
A_DIM=21 # measured continuous mass 0..20, triangular local basis
FAMILIES=tuple(FIELDS)

@dataclass(frozen=True)
class Config:
 windows:int=6
 max_labels:int=32
 max_sources:int=2048
 min_cal_new_accuracy:float=.80
 min_cal_margin:float=.15
 max_mass_error:float=1.
 def __post_init__(self):
  require(type(self.windows)is int and 2<=self.windows<=8 and type(self.max_labels)is int and 2<=self.max_labels<=32 and type(self.max_sources)is int and 32<=self.max_sources<=4096,'bounded independent sources and internal chart')
  require(.75<=self.min_cal_new_accuracy<=1 and 0<self.min_cal_margin<=1 and 0<self.max_mass_error<=2,'frozen conservative CAL gate')
 @property
 def digest(self):return sha(canon(asdict(self)))

def mass_basis(m):
 require(type(m)in (float,int)and math.isfinite(m)and 0<=m<=20,'actual measured mass within A support')
 lo=int(math.floor(m));hi=int(math.ceil(m));v=np.zeros(A_DIM,dtype=np.float64)
 if lo==hi:v[lo]=1.
 else:v[lo]=hi-m;v[hi]=m-lo
 return v

def label_of(m,f):
 z=[v for a,v in m.labels if a==f];require(len(z)==1,'one measured typed B property');return z[0]
def digest_arr(v):return sha(np.ascontiguousarray(v,dtype='<f8').tobytes())
def bytes_arr(v):return np.ascontiguousarray(v,dtype='<f8').tobytes()
def slot_vec(v):return np.frombuffer(v,dtype='<f8')

class ExpandableChart:
 """Two independent FIT/CAL windows for new measured labels; old slot and
 bridge coefficients never rewritten. A/B operators can qualify separately.
 A→B conflicting new category remains without an operator (no fallthrough).
 B→A may learn a valid property map even if A cannot identify category.
 """
 def __init__(self,registry:Registry,config=Config()):
  require(type(registry)is Registry and registry.windows==config.windows and type(config)is Config,'exact prospective registry/config')
  self.registry=registry;self.config=config;self._pins=(registry.digest,config.digest);self._sources={};self._history=set();self._windows={};self._slots={f:[]for f in FAMILIES};self._a={f:{}for f in FAMILIES};self._b={f:{}for f in FAMILIES};self._pending={f:{}for f in FAMILIES};self._first={f:None for f in FAMILIES};self._receipts=[]
 def _check(self):require((self.registry.digest,self.config.digest)==self._pins,'exact fixed source registry and config')
 def _prepare(self,rows,w,splitset,admit):
  uniq={};seen=set();staged={};names={}
  for s in rows:
   require(type(s)is Source and type(s.revision)is int and s.revision==0 and type(s.window)is int and s.window==w and type(s.raw)is bytes and s.split in splitset and s.source_id=='v25-'+s.digest[:32] and s.digest not in seen and s.digest not in self._history,'exact source revision/split/window and no held replay')
   g=pair_group(s.raw);require(g is not None and self.registry.allows(w,s.split,g),'exact source family registry');f=parse(s.raw);require(f is not None,'actual source grammar')
   for p in f.participants:
    ref=p.identity.text(s.raw);name=p.name.text(s.raw);require(ref not in names or names[ref]==name,'actual immutable name/ref within family');names[ref]=name
   m=measurements(s);require(len(m)==2 and all(x.group==g and x.source_sha==s.digest and x.window==w and x.split==s.split and 0<=x.mass<=20 for x in m),'actual literal property span join');seen.add(s.digest);staged[s.source_id]=s
   for x in m:uniq.setdefault((x.key,x.split,x.group),x)
  for split,context in product(splitset,CONTEXTS):
   groups={x.group for x in uniq.values()if x.split==split and x.situation==context};require(groups=={g for i,sp,g in self.registry.groups if i==w and sp==split},'exact two independent groups per split/context')
  if admit:require(len(self._sources)+len(staged)<=self.config.max_sources,'bounded source ledger')
  return staged,tuple(uniq.values())
 @staticmethod
 def _support(rows,f,l):
  return {s:{c:len({m.group for m in rows if m.split==s and m.situation==c and label_of(m,f)==l})for c in CONTEXTS}for s in ('fit','cal')}
 @staticmethod
 def _fit(rows,f,labels):
  # Local operators fitted only to public observed property values; no token,
  # identity/role/output feature in either direction. Equal group weights by
  # dedup source support. A→B independent conditional columns; B→A local
  # measured A-distribution rows, not generated object descriptions.
  fit=[x for x in rows if x.split=='fit'];groups=Counter((x.window,x.group,x.situation)for x in fit);tot=np.zeros(A_DIM);a={l:np.zeros(A_DIM)for l in labels};b={l:np.zeros(A_DIM)for l in labels};cnt=Counter()
  for m in fit:
   l=label_of(m,f)
   if l not in a:continue
   wt=1/groups[m.window,m.group,m.situation];x=mass_basis(m.mass);tot+=wt*x;a[l]+=wt*x;b[l]+=wt*x;cnt[l]+=wt
  for l in labels:
   a[l]=np.divide(a[l],tot,out=np.zeros(A_DIM),where=tot>0);b[l]=b[l]/max(cnt[l],1e-12)
  return a,b
 @staticmethod
 def _predict_a(a,m):
  scores={l:float(mass_basis(m.mass)@slot_vec(v))for l,v in a.items()};order=sorted(scores,key=lambda l:(-scores[l],l));return (None,0.)if not order or scores[order[0]]<=0 else (order[0],scores[order[0]]-(scores[order[1]]if len(order)>1 else 0.))
 @staticmethod
 def _predict_b(b,f,m):
  v=b.get(label_of(m,f));return None if v is None else float(slot_vec(v)@np.arange(A_DIM,dtype=np.float64))
 def _gate_a(self,before,candidate,rows,f,new):
  checks=[];old_ok=True;new_n=0;new_good=0
  for m in rows:
   if m.split!='cal':continue
   l=label_of(m,f);pred,margin=self._predict_a(candidate,m);prior,_=self._predict_a(before,m)
   if l in new:new_n+=1;new_good+=pred==l and margin>=self.config.min_cal_margin
   elif l in before:old_ok &= pred==prior
   checks.append((l,pred,margin,prior))
  return dict(new_n=new_n,new_good=new_good,old_unchanged=bool(old_ok),qualified=bool(new_n and new_good/new_n>=self.config.min_cal_new_accuracy and old_ok),cal_rows=len(checks),cal_sha=sha(canon(checks)))
 def _gate_b(self,candidate,rows,f,new):
  checks=[]
  for m in rows:
   if m.split=='cal'and label_of(m,f)in new:
    p=self._predict_b(candidate,f,m);checks.append((label_of(m,f),m.mass,p,abs(p-m.mass)if p is not None else None))
  ok=bool(checks and all(x[3]is not None and x[3]<=self.config.max_mass_error for x in checks));return dict(new_n=len(checks),qualified=ok,max_abs_error=max((x[3]for x in checks if x[3]is not None),default=None),cal_sha=sha(canon(checks)))
 def observe(self,rows,w):
  self._check();candidate=copy.deepcopy(self);out=candidate._admit(tuple(rows),w);self.__dict__=candidate.__dict__;return copy.deepcopy(out)
 def _admit(self,rows,w):
  require(type(w)is int and w==len(self._windows)and 0<=w<self.config.windows,'strict next source window');staged,ms=self._prepare(rows,w,('fit','cal'),True);oldslots=copy.deepcopy(self._slots);olda=copy.deepcopy(self._a);oldb=copy.deepcopy(self._b)
  self._sources.update(staged);self._history.update(s.digest for s in staged.values());self._windows[w]=ms;details={}
  for f in FAMILIES:
   labels=sorted({label_of(m,f)for m in ms if m.split=='fit'});qualified=[];support={}
   for l in labels:
    g=self._support(ms,f,l);support[l]=g;ok=all(n==2 for d in g.values()for n in d.values());last=self._pending[f].get(l,-2)
    if ok:self._pending[f][l]=w
    if ok and last==w-1 and l not in self._slots[f]:qualified.append(l)
   require(len(self._slots[f])+len(qualified)<=self.config.max_labels,'bounded internal label coordinates; no silent eviction')
   self._slots[f].extend(qualified);decisions={}
   if qualified:
    # New schema coordinate allocation does not imply a cross-space bridge.
    older=self._windows[w-1];fit_a,fit_b=self._fit(older+ms,f,self._slots[f]);a={**self._a[f],**{l:bytes_arr(fit_a[l])for l in qualified}};b={**self._b[f],**{l:bytes_arr(fit_b[l])for l in qualified}}
    ca=[self._gate_a(self._a[f],a,win,f,qualified)for win in (older,ms)];cb=[self._gate_b(b,win,f,qualified)for win in (older,ms)];qa=all(x['qualified']for x in ca);qb=all(x['qualified']for x in cb)
    if qa:self._a[f]=a
    if qb:self._b[f]=b
    decisions=dict(new_labels=qualified,A_to_B_cal=ca,B_to_A_cal=cb,A_to_B_qualified=qa,B_to_A_qualified=qb)
    if self._first[f]is None:self._first[f]=(dict(self._a[f]),dict(self._b[f]))
   require(self._slots[f][:len(oldslots[f])]==oldslots[f]and all(self._a[f][k]==v for k,v in olda[f].items())and all(self._b[f][k]==v for k,v in oldb[f].items()),'exact stable old slots and maps; no global refit')
   details[f]=dict(support=support,slots=self._slots[f].copy(),active_A_to_B=sorted(self._a[f]),active_B_to_A=sorted(self._b[f]),old_slots_preserved=True,old_maps_preserved=True,decisions=decisions)
  r=dict(window=w,sources=len(staged),measurement_count=len(ms),source_receipts=[(s.source_id,s.digest,s.split)for s in sorted(staged.values(),key=lambda z:z.source_id)],measurements=[m.digest for m in ms],details=details,capacity=self.capacity(),native_updates=0);self._receipts.append(r);return r
 def capacity(self):
  active=sum(len(x)for x in self._a.values())+sum(len(x)for x in self._b.values());slots=sum(map(len,self._slots.values()));limit=2*len(FAMILIES)*self.config.max_labels*A_DIM
  require(active*A_DIM<=limit,'bounded cross-space coefficient allocation')
  return dict(local_internal_reserved_dim=A_DIM+len(FAMILIES)*self.config.max_labels,active_local_dim=A_DIM+slots,max_operator_coefficients_per_policy=limit,adaptive_active_coefficients=active*A_DIM)
 def snapshot(self):
  self._check();d=dict(registry=self.registry.digest,config=self.config.digest,slots=self._slots,pending=self._pending,map_hash={f:{'A_to_B':{k:sha(v)for k,v in self._a[f].items()},'B_to_A':{k:sha(v)for k,v in self._b[f].items()}}for f in FAMILIES},source_history=sorted(self._history),receipts=self._receipts,capacity=self.capacity());return dict(copy.deepcopy(d),sha256=sha(canon(d)))
 def descriptor(self,m):
  # Stable typed descriptor only. Existing identity and B coordinate index
  # never change on schema expansion; fixed 64D block sketch independent of
  # internal reserved (>64D) coordinate count. Native cue never overridden.
  identity=code(2501,'identity',[m.ref],20);A=mass_basis(m.mass);a=sum(A[j]*code(2501,'mass-basis',[j],12)for j in range(A_DIM));b=[];coords=[]
  for f in FAMILIES:
   l=label_of(m,f);idx=self._slots[f].index(l)if l in self._slots[f]else None;coords.append((f,l,idx));b.append(code(2501,'measured-'+f,[idx,l],12)if idx is not None else np.zeros(12))
  ctx=code(2501,'literal-context',[m.situation],8);v=np.concatenate([identity,a,*b,ctx]).astype('<f4');require(v.shape==(64,),'fixed native64 descriptor, no injection')
  return dict(identity_sha=sha(identity.astype('<f4').tobytes()),typed64_sha=sha(v.tobytes()),local_coordinates=coords,native_applied=False)
 def diagnostic(self,rows,q):
  before=self.snapshot()['sha256'];q=np.asarray(q);require(q.shape==(64,)and q.dtype==np.dtype('float32')and np.isfinite(q).all(),'exact unchanged native64 passthrough');w=max(self._windows);_,ms=self._prepare(rows,w,('heldout',),False);out={}
  for f in FAMILIES:
   cumulative=[m for win in self._windows.values()for m in win];da,db=self._fit(cumulative,f,self._slots[f]);dense=({l:bytes_arr(v)for l,v in da.items()},{l:bytes_arr(v)for l,v in db.items()});fixed=self._first[f]or({},{});adaptive=(self._a[f],self._b[f]);policies={'fixed':fixed,'adaptive':adaptive,'dense_refit_same_reserved_capacity':dense};out[f]={}
   for name,(a,b)in policies.items():
    p=[(label_of(m,f),self._predict_a(a,m)[0],m.mass,self._predict_b(b,f,m))for m in ms];err=[abs(x[2]-x[3])for x in p if x[3]is not None];out[f][name]=dict(n=len(p),A_to_B_correct=sum(x[0]==x[1]for x in p),A_to_B_qualified_label_coverage=sum(x[1]is not None and x[0]in a for x in p),B_to_A_coverage=len(err),B_to_A_mae=float(np.mean(err))if err else None,by_label={l:dict(n=sum(x[0]==l for x in p),correct=sum(x[0]==l and x[1]==l for x in p),B_to_A_coverage=sum(x[0]==l and x[3]is not None for x in p))for l in sorted(set(x[0]for x in p))})
  require(self.snapshot()['sha256']==before,'held read-only schema/maps');return dict(window=w,native_vector_b64=base64.b64encode(q.tobytes()).decode(),native_vector_sha=sha(q.tobytes()),snapshot_sha=before,metrics=out,descriptors=[self.descriptor(m)for m in ms],native_updates=0,release_permitted=False)
