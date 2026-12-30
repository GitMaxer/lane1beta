"""V29: scalable sparse identity coordinates and local role tangents.
No global QR span exhaustion, no native owner, no target/token API. Detached
actual source VECTOR qualification only; native efficacy remains separate.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import hashlib,math,copy
import numpy as np
from typed_geometry import require,sha,canon

ROLES=('sender','recipient');ANGLE=.35;MIX=.25;PROJECTION=.75

def anchor(k):
 b=hashlib.sha256(canon(k)).digest();return (2*np.unpackbits(np.frombuffer(b,dtype=np.uint8))[:64].astype(np.float64)-1)/8

def unit(x):
 x=np.asarray(x,dtype=np.float64);n=float(np.linalg.norm(x));require(x.shape==(64,)and np.isfinite(x).all()and n>1e-10,'nondegenerate native64');return x/n

def project(v,a):return unit(np.asarray(v,dtype=np.float64)-float(v@a)*a)
def xsha(v):return sha(np.ascontiguousarray(v,dtype='<f8').tobytes())

def valid_ref(s):return type(s)is str and 0<len(s)<=128 and s.isascii()and all(c.isalnum()or c in ('_','-')for c in s)
def hexsha(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)

@dataclass(frozen=True)
class Observation:
 ref:str;role:str;source_sha:str;occurrence:str;split:str;window:int;q:bytes
 def __post_init__(self):
  require(valid_ref(self.ref)and self.role in ROLES and hexsha(self.source_sha)and type(self.occurrence)is str and bool(self.occurrence)and self.split in ('fit','cal','heldout','observe')and type(self.window)is int and self.window>=0 and type(self.q)is bytes and len(self.q)==256,'bounded literal source observation')
  unit(np.frombuffer(self.q,dtype='<f4'))
 @property
 def vector(self):return unit(np.frombuffer(self.q,dtype='<f4'))
 @property
 def digest(self):return sha(canon(dict(ref=self.ref,role=self.role,source=self.source_sha,occurrence=self.occurrence,split=self.split,window=self.window,q=sha(self.q))))

class Registry:
 """Implicit sparse one-hot identity slots: coordinate assignment never moves.
 Supplied literal inventory is explicitly distinguished from source-enrolled
 identity. New source-enrolled ref needs independent raw evidence for both roles
 in two consecutive windows. Replays and held observations cannot enroll.
 """
 def __init__(self,known=(),capacity=512):
  require(type(capacity)is int and 4<=capacity<=4096 and len(known)<=capacity and len(set(known))==len(known)and all(valid_ref(x)for x in known),'bounded unique supplied roster');self.capacity=capacity;self._ids=list(known);self._supplied=set(known);self._evidence={};self._history=set();self._window=-1
 def slot(self,ref):return self._ids.index(ref)if ref in self._ids else None
 def identity(self,ref):return anchor(('v29-native-identity',ref))if self.slot(ref)is not None else None
 def snapshot(self):return dict(capacity=self.capacity,slots=list(self._ids),supplied=sorted(self._supplied),evidence=sorted((r,w,sorted(s))for r,(w,s)in self._evidence.items()),history=sorted(self._history),window=self._window)
 def admit(self,obs,w):
  require(type(w)is int and w==self._window+1,'strict fresh observation window');g=defaultdict(lambda:defaultdict(set));seen=set();rows=tuple(obs)
  for o in rows:
   require(type(o)is Observation and o.split=='observe'and o.window==w and o.source_sha not in seen and o.source_sha not in self._history,'new actual source raw, no held/replay admission');seen.add(o.source_sha);g[o.ref][o.role].add(o.source_sha)
  pending={r:(w,set().union(*v.values()))for r,v in g.items()if set(v)==set(ROLES)};added=sorted(r for r in pending if self.slot(r)is None and r in self._evidence and self._evidence[r][0]==w-1 and not pending[r][1]&self._evidence[r][1]);require(len(self._ids)+len(added)<=self.capacity,'no identity eviction; bounded sparse capacity');self._ids.extend(added);self._history.update(seen);self._evidence=pending;self._window=w;return tuple(added)

class Axis:
 """A shared learned bridge with per-identity orthogonal tangent. Adapting
 role does not rewrite identity slot/anchor. FIT/CAL source families disjoint;
 if CAL fails, fixed is returned, not an unqualified adaptive signal.
 """
 def __init__(self,registry):
  require(type(registry)is Registry,'exact registry');self.registry=registry;self.base=anchor(('v29-role','sender_minus_recipient'));self.fitted=self.base.copy();self.deranged=self.base.copy();self.local={};self.qualified=False;self.receipt=None;self._fit_sources=frozenset();self._cal_sources=frozenset()
 @staticmethod
 def _contrasts(rows,split,reg):
  seen=set();g=defaultdict(lambda:defaultdict(list));src=set()
  for o in rows:
   require(type(o)is Observation and o.split==split and o.occurrence not in seen and reg.slot(o.ref)is not None,'exact unique observed source occurrence/known literal identity');seen.add(o.occurrence);src.add(o.source_sha);g[o.ref][o.role].append(o.vector)
  require(g and all(set(v)==set(ROLES)for v in g.values()),'paired observed role support')
  out={}
  for r,v in sorted(g.items()):
   a=reg.identity(r);d=np.mean(v['sender'],axis=0)-np.mean(v['recipient'],axis=0);n=np.linalg.norm(d-(d@a)*a)
   if n>1e-8:out[r]=project(d,a)
  require(set(out)==set(g),'nondegenerate every source role contrast');return out,src
 def fit(self,fit,cal):
  require(self.receipt is None,'one frozen FIT/CAL chart; no held retuning');f,fs=self._contrasts(tuple(fit),'fit',self.registry);c,cs=self._contrasts(tuple(cal),'cal',self.registry);require(len(f)>=2 and len(c)>=1 and not set(f)&set(c)and not fs&cs,'independent CAL identity/source groups')
  roles=list(f);avg=unit(np.mean(list(f.values()),axis=0));flipped=np.mean([(-1 if i%2 else 1)*f[r]for i,r in enumerate(roles)],axis=0);sham=self.base if np.linalg.norm(flipped)<1e-8 else unit(flipped)
  self.fitted=unit((1-MIX)*self.base+MIX*avg);self.deranged=unit((1-MIX)*self.base+MIX*sham);self.local=f;self._fit_sources=frozenset(fs);self._cal_sources=frozenset(cs)
  checks={r:{m:float(v@project(axis,self.registry.identity(r)))for m,axis in [('fixed',self.base),('adaptive',self.fitted),('deranged',self.deranged)]}for r,v in c.items()}
  self.qualified=all(z['adaptive']>=z['fixed']+.01 and z['adaptive']>=z['deranged']+.01 for z in checks.values())
  self.receipt=dict(fit=list(f),cal=list(c),fit_source_count=len(fs),cal_source_count=len(cs),fit_source_sha=sha(canon(sorted(fs))),cal_source_sha=sha(canon(sorted(cs))),base_sha=xsha(self.base),adaptive_sha=xsha(self.fitted),deranged_sha=xsha(self.deranged),cal_alignment=checks,qualified=self.qualified,active='adaptive'if self.qualified else 'fixed',parameters=dict(shared_axis=64,local_dense_same_roster_cap=64*self.registry.capacity,active_local_dense=64*len(f)))
  return copy.deepcopy(self.receipt)
 def direction(self,ref,role,mode='active'):
  require(role in ROLES and mode in ('active','fixed','adaptive_hypothesis','deranged','dense'),'exact declared role/mode');a=self.registry.identity(ref)
  if a is None:return None
  v=self.base if mode=='fixed'or mode=='active'and not self.qualified else self.fitted if mode in ('active','adaptive_hypothesis')else self.deranged if mode=='deranged'else self.local.get(ref,self.base)
  b=project(v,a);d=math.sqrt(PROJECTION)*a+(1 if role=='sender'else -1)*math.sqrt(1-PROJECTION)*b;require(abs(float(d@a)-math.sqrt(PROJECTION))<1e-10 and abs(np.linalg.norm(d)-1)<1e-10,'exact local stable identity projection');return d
 def transport(self,q,ref,role,mode='active'):
  q=np.asarray(q);require(q.shape==(64,)and q.dtype==np.dtype('float32')and np.isfinite(q).all(),'actual native64 interface');h=self.direction(ref,role,mode)
  if h is None or np.linalg.norm(q)<=1e-12:return q.copy(),dict(status='stock_unknown_or_zero',state=self.receipt,angle=0.)
  u=unit(q);t=project(h,u);n=float(np.linalg.norm(q.astype(np.float64)));y=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*t)).astype(np.float32);ratio=float(np.linalg.norm(y.astype(np.float64))/n);angle=float(np.arccos(np.clip(unit(y)@u,-1,1)));require(abs(ratio-1)<2e-6 and abs(angle-ANGLE)<2e-6,'matched norm and angle');return y,dict(status='transported',angle=angle,norm_ratio=ratio,identity_slot=self.registry.slot(ref),anchor_sha=xsha(self.registry.identity(ref)),mode=mode)
 def alignment(self,held):
  require(self.receipt is not None,'frozen FIT/CAL before held');h,hs=self._contrasts(tuple(held),'heldout',self.registry);require(not set(h)&set(self.receipt['fit']+self.receipt['cal'])and not hs&(self._fit_sources|self._cal_sources),'independent held identity/source groups');return {r:{m:float(v@project(self.direction(r,'sender',m),self.registry.identity(r)))for m in ('active','fixed','adaptive_hypothesis','deranged','dense')}for r,v in h.items()}
