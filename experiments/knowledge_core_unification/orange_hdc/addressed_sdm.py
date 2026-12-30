"""Versioned synthetic source-pointer SDM; geometry only proposes candidate."""
from dataclasses import dataclass
import numpy as np
from versioned_bundle import Key,commitment,atom,code,digest,require,VersionedBundle
@dataclass(frozen=True,slots=True)
class SDMEntry:
 revision:int
 commitment:str
 locations:tuple
class AddressedSDM:
 def __init__(self,seed,d=1024,addr=128,vocab=128,locations=8,k=3):
  require(type(seed)is int and all(type(v)is int and v>0 for v in(d,addr,vocab,locations,k))and k<=locations,'SDM bounds');self.seed=seed;self.d=d;self.addr=addr;self.vocab=vocab;self.k=k
  self.hard=np.stack([atom(seed,'hard-address',i,addr)for i in range(locations)]);self.book=np.stack([atom(seed,'pointer',i,d)for i in range(vocab)]);self.book_float=self.book.astype(np.float32);self.banks=[np.zeros(d,dtype=np.int32)for _ in range(locations)];self.loads=[0]*locations;self.directory={};self.tombstones={};self.epoch=0
 def address(self,key):return atom(self.seed,'source-address',digest([key.identity,key.role,key.context,key.relation,key.source]),self.addr)
 def location(self,a):
  require(a.shape==(self.addr,)and np.all((a==1)|(a==-1)),'bipolar address');s=self.hard.astype(np.int32)@a.astype(np.int32);return tuple(map(int,np.argsort(-s,kind='stable')[:self.k]))
 def _binding(self,key,p):return code(self.seed,key,self.d)*self.book[p]
 def _stage(self,ids,delta):return {j:VersionedBundle._checked(self,self.banks[j].astype(np.int64)+delta.astype(np.int64))for j in ids}
 def _apply(self,staged):
  for j,v in staged.items():self.banks[j]=v
 def insert(self,key,rev,p):
  require(type(key)is Key and key not in self.directory and type(rev)is int and rev>=0 and rev>self.tombstones.get(key,-1)and type(p)is int and 0<=p<self.vocab,'new source');j=self.location(self.address(key));staged=self._stage(j,self._binding(key,p));self._apply(staged)
  for i in j:self.loads[i]+=1
  self.directory[key]=SDMEntry(rev,commitment(key,rev,p),j);self.epoch+=1
 def _old(self,key,rev,p):
  e=self.directory.get(key);require(e is not None and type(rev)is int and e.revision==rev and type(p)is int and 0<=p<self.vocab and e.commitment==commitment(key,rev,p),'current source proof');return e
 def replace(self,key,rev,p,new_rev,new_p):
  e=self._old(key,rev,p);require(type(new_rev)is int and new_rev>rev and type(new_p)is int and 0<=new_p<self.vocab,'new revision');d=self._binding(key,new_p).astype(np.int64)-self._binding(key,p).astype(np.int64);self._apply(self._stage(e.locations,d));self.directory[key]=SDMEntry(new_rev,commitment(key,new_rev,new_p),e.locations);self.epoch+=1
 def retract(self,key,rev,p,tomb):
  e=self._old(key,rev,p);require(type(tomb)is int and tomb>rev,'monotone tombstone');self._apply(self._stage(e.locations,-self._binding(key,p).astype(np.int64)))
  for j in e.locations:self.loads[j]-=1
  del self.directory[key];self.tombstones[key]=tomb;self.epoch+=1
 def query(self,key,rev,a,q,weighted=False):
  require(type(key)is Key and type(rev)is int and type(weighted)is bool,'typed query');e=self.directory.get(key)
  if e is None or e.revision!=rev:return dict(status='unqualified',candidate=None)
  require(q.shape==(self.d,)and np.all((q==1)|(q==-1)),'bipolar binding cue');j=self.location(a)
  if weighted:u=sum(self.banks[i].astype(np.float64)/max(1,self.loads[i])for i in j);score=self.book.astype(np.float64)@(u*q)
  else:
   u=np.sum([self.banks[i].astype(np.int64)for i in j],axis=0);require(self.d*int(np.max(np.abs(u)))<2**23,'exact score bound');score=self.book_float@(u.astype(np.float32)*q)
  p=int(score.argmax());ok=e.commitment==commitment(key,rev,p)
  return dict(status='verified'if ok else'candidate_refused',candidate=p if ok else None,overlap=len(set(j)&set(e.locations)))
