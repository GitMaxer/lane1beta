"""Bounded detached exact pointer lifecycle with load-balanced source shards."""
from dataclasses import dataclass
import hashlib,json,math
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
from source_key_capacity import address,commitment
from osc_recognition import require

@dataclass(frozen=True,slots=True)
class Entry:
 revision:int
 shard:int
 digest:bytes

def conservative_capacity(book,alpha=.05):
 require(type(book)is WalshBook and 0<alpha<1,'conditional model limits');h=(book.d-book.cross_geometry()['max_abs_cross_spectrum'])//2;require(h>0,'nonidentical codebook')
 return 1+int(h/(2*math.log((book.vocab-1)/alpha)))

class ShardedWalsh:
 def __init__(self,book,scorer,shards,policy,cap=None):
  require(type(book)is WalshBook and type(scorer)is FastWalsh and type(shards)is int and 2<=shards<=512 and policy in('first','two')and (cap is None or type(cap)is int and 1<=cap<=32767),'fixed bounded shard scheme');self.book=book;self.scorer=scorer;self.shards=shards;self.policy=policy;self.cap=cap;self.counters=np.zeros((shards,book.d),dtype=np.int16);self.loads=np.zeros(shards,dtype=np.int32);self.directory={};self.tomb={}
 def _choices(self,path):
  require(type(path)is tuple and 1<=len(path)<=16 and all(type(x)is int and 0<=x<2**31 for x in path),'canonical source path');x=hashlib.sha256(json.dumps(['lane.hdc.source-shard.v1',self.book.seed,list(path)],separators=(',',':')).encode()).digest();a=int.from_bytes(x[:8],'little')%self.shards;b=int.from_bytes(x[8:16],'little')%(self.shards-1);b+=b>=a;return a,b
 def _bind(self,path,val):
  require(type(val)is int and 0<=val<self.book.vocab,'exact pointer index');return address(self.book.seed,path,self.book.d)*self.book.rows(np.array([val]))[0]
 def _revision(self,rev):require(type(rev)is int and 0<=rev<2**63,'bounded source revision')
 def _delta(self,i,delta):
  z=self.counters[i].astype(np.int32)+delta.astype(np.int32);require(np.max(z)<=32767 and np.min(z)>=-32768,'bounded counters');return z.astype(np.int16)
 def insert(self,path,rev,val):
  self._revision(rev);a,b=self._choices(path);require(path not in self.directory and rev>self.tomb.get(path,-1),'current source revision');i=a if self.policy=='first'or self.loads[a]<=self.loads[b]else b
  if self.cap is not None and self.loads[i]>=self.cap:return False
  z=self._delta(i,self._bind(path,val));e=Entry(rev,i,commitment(path,rev,val));self.counters[i]=z;self.loads[i]+=1;self.directory[path]=e;return True
 def _current(self,path,rev,val):
  self._revision(rev);e=self.directory.get(path);require(e is not None and e.revision==rev and e.digest==commitment(path,rev,val),'exact current pointer proof');return e
 def replace(self,path,rev,val,new_rev,new_val):
  self._revision(new_rev);e=self._current(path,rev,val);require(new_rev>rev,'advance revision');z=self._delta(e.shard,self._bind(path,new_val).astype(np.int32)-self._bind(path,val));n=Entry(new_rev,e.shard,commitment(path,new_rev,new_val));self.counters[e.shard]=z;self.directory[path]=n
 def retract(self,path,rev,val,tomb):
  self._revision(tomb);e=self._current(path,rev,val);require(tomb>rev,'advance tombstone');z=self._delta(e.shard,-self._bind(path,val));self.counters[e.shard]=z;self.loads[e.shard]-=1;del self.directory[path];self.tomb[path]=tomb
 def query(self,path,rev):
  self._revision(rev);e=self.directory.get(path)
  if e is None or e.revision!=rev:return None,False,None
  q=address(self.book.seed,path,self.book.d).astype(np.int32)*self.counters[e.shard];scores=self.scorer.scores(self.book,q);p=int(scores.argmax());z=scores[p];tie=int(np.count_nonzero(scores==z))!=1
  return (p if e.digest==commitment(path,rev,p)and not tie else None),True,tie
