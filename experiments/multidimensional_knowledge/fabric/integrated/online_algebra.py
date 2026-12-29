"""Exact incremental finite-field row algebra, append-only atom IDs."""
import itertools,hashlib,json
from dataclasses import dataclass
import numpy as np
from virtual_geometry import rref_many

class Schema:
 def __init__(self,a=12,v=16):
  self.a=a;self.ids={(i,j):i*v+j for i in range(a)for j in range(v)};self.counts=[v]*a
 def add(self,axis):
  if type(axis)is not int or not 0<=axis<self.a:raise ValueError("axis")
  v=self.counts[axis];self.ids[axis,v]=len(self.ids);self.counts[axis]+=1;return v
 def vector(self,x):
  if len(x)!=self.a or any(type(v)is not int for v in x):raise ValueError("coords")
  try:idx=[self.ids[a,v]for a,v in enumerate(x)]
  except KeyError as exc:raise ValueError("unknown coordinate atom")from exc
  q=np.zeros(len(self.ids),np.int64);q[idx]=1;return q
 def matrix(self,xx):return np.array([self.vector(tuple(map(int,x)))for x in xx],np.int64)

@dataclass(frozen=True,slots=True)
class Record:
 source:str
 rev:int
 x:tuple
 y:int
 active:bool=True

class OnlineBasis:
 def __init__(self,schema,p=5,cap=1024):
  self.schema=schema;self.p=p;self.cap=cap;self.maps=np.array([(0,)+s for s in itertools.permutations(range(1,p))],np.int64)
  self.inv=np.argsort(self.maps,axis=1);self.records={};self.history={};self.events={}
  self.R=np.zeros((0,len(schema.ids)),np.int64);self.B=np.zeros((0,len(self.maps)),np.int64)
  self.piv=[];self.basis_sources=[];self.valid=np.ones(len(self.maps),bool);self.epoch=0
  self.stats={"append":0,"basis_rebuild":0,"nonbasis_repair":0,"expansion":0}
 def _insert_constraint(self,rec):
  p=self.p;x=self.schema.vector(rec.x);y=self.maps[:,rec.y].copy()
  for row,pivot in enumerate(self.piv):
   w=x[pivot];x=(x-w*self.R[row])%p;y=(y-w*self.B[row])%p
  if not np.any(x):
   self.valid &= y==0;return
  pivot=int(np.flatnonzero(x)[0]);inv=pow(int(x[pivot]),-1,p);x=x*inv%p;y=y*inv%p
  c=self.R[:,pivot].copy();self.R=(self.R-c[:,None]*x)%p;self.B=(self.B-c[:,None]*y)%p
  where=int(np.searchsorted(self.piv,pivot));self.R=np.insert(self.R,where,x,axis=0);self.B=np.insert(self.B,where,y,axis=0)
  self.piv.insert(where,pivot);self.basis_sources.append(rec.source)
 def _recheck_nonbasis(self):
  self.valid=np.ones(len(self.maps),bool)
  rest=[r for r in self.records.values()if r.active and r.source not in self.basis_sources]
  if not rest:return
  x=self.schema.matrix([r.x for r in rest]);y=self.maps[:,[r.y for r in rest]].T
  w=x[:,self.piv];res=(x-w@self.R)%self.p
  if np.any(res):raise RuntimeError("nonbasis changed rank")
  self.valid=np.all((y-w@self.B)%self.p==0,axis=0)
 def _rebuild(self):
  self.R=np.zeros((0,len(self.schema.ids)),np.int64);self.B=np.zeros((0,len(self.maps)),np.int64);self.piv=[];self.basis_sources=[];self.valid=np.ones(len(self.maps),bool)
  for r in self.records.values():
   if r.active:self._insert_constraint(r)
 def add_atom(self,axis):
  v=self.schema.add(axis);self.R=np.pad(self.R,((0,0),(0,1)));self.epoch+=1;self.stats["expansion"]+=1;return v
 def apply(self,event,source,op,expected,x=None,y=None):
  receipt=(source,op,expected,x,y)
  if event in self.events:
   if self.events[event]!=receipt:raise ValueError("event conflict")
   return False
  if len(self.events)>=self.cap:raise ValueError("history cap")
  if not isinstance(source,str)or not source or not isinstance(event,str)or not event:raise ValueError("source/event")
  old=self.records.get(source)
  if op=='append':
   if old is not None or expected!=-1 or type(x)is not tuple or type(y)is not int or not 0<=y<self.p:raise ValueError("append")
   self.schema.vector(x);r=Record(source,0,x,y)
  elif op=='correct':
   if old is None or not old.active or expected!=old.rev or x is not None or type(y)is not int or not 0<=y<self.p:raise ValueError("correct")
   r=Record(source,old.rev+1,old.x,y)
  elif op=='retract':
   if old is None or not old.active or expected!=old.rev or x is not None or y is not None:raise ValueError("retract")
   r=Record(source,old.rev+1,old.x,old.y,False)
  else:raise ValueError("op")
  self.records[source]=r;self.history[(source,r.rev)]=r;self.events[event]=receipt
  if op=='append':self._insert_constraint(r);self.stats["append"]+=1
  elif source in self.basis_sources:self._rebuild();self.stats["basis_rebuild"]+=1
  else:self._recheck_nonbasis();self.stats["nonbasis_repair"]+=1
  self.epoch+=1;return True
 def _pred(self,x,valid):
  X=self.schema.matrix(x);w=X[:,self.piv]
  q=(X-w@self.R)%self.p;known=(q==0).all(1)
  z=w@self.B%self.p
  y=self.inv[np.arange(len(self.maps))[None,:],z]
  return y,known
 def qualify(self,vx,vy,min_qual=32):
  yp,k=self._pred(vx,self.valid)
  if int(k.sum())<min_qual:return np.zeros_like(self.valid)
  return self.valid&np.all(~k[:,None]|(yp==np.asarray(vy)[:,None]),axis=0)
 def predict(self,x,vx,vy):
  valid=self.qualify(vx,vy)
  if not valid.any():return np.full(len(x),-1)
  y,k=self._pred(x,valid);y=y[:,valid]
  return np.where(k&(y==y[:,0,None]).all(1),y[:,0],-1)
 @property
 def basis_bytes(self):return self.R.nbytes+self.B.nbytes+self.valid.nbytes+self.maps.nbytes+self.inv.nbytes
 def active(self):return [r for r in self.records.values()if r.active]

def batch(schema,records,vx,vy,x,p=5):
 maps=np.array([(0,)+s for s in itertools.permutations(range(1,p))]);inv=np.argsort(maps,axis=1)
 F=schema.matrix([r.x for r in records]);Y=maps[:,[r.y for r in records]].T
 z,piv=rref_many(F,Y,p);d=F.shape[1];R=z[:len(piv),:d];B=z[:len(piv),d:];valid=np.all(z[len(piv):,d:]==0,axis=0)
 def pred(xx):
  Q=schema.matrix(xx);w=Q[:,piv];know=((Q-w@R)%p==0).all(1);zp=w@B%p;return inv[np.arange(len(maps))[None,:],zp],know
 yp,k=pred(vx)
 valid &= np.all(~k[:,None]|(yp==np.asarray(vy)[:,None]),axis=0)
 if k.sum()<32 or not valid.any():return np.full(len(x),-1),len(piv),0
 y,k=pred(x);y=y[:,valid]
 return np.where(k&(y==y[:,0,None]).all(1),y[:,0],-1),len(piv),int(valid.sum())
