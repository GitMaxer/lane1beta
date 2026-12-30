"""Deterministic exact address geometry, separate from authority or semantics."""
import hashlib,json
import numpy as np
from map_capacity import distances,admission

def require(c,m):
 if not c:raise ValueError(m)

def address(seed,path,d,domain='source'):
 require(type(seed)is int and type(path)is tuple and 1<=len(path)<=16 and all(type(x)is int and 0<=x<2**31 for x in path)and type(d)is int and 0<d<=65536,'bounded typed source path')
 require(type(domain)is str and domain in('source','field','group','pointer'),'fixed address domain')
 payload=json.dumps(['lane.hdc.source-address.v1',domain,seed,list(path),d],separators=(',',':')).encode('ascii');raw=hashlib.shake_256(payload).digest((d+7)//8)
 return np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder='little',count=d).astype(np.int8)*2-1

def key(seed,path,d,kind):
 if kind=='whole':return address(seed,path,d)
 if kind=='product':return np.prod([address(seed,(i,x),d,'field')for i,x in enumerate(path)],axis=0,dtype=np.int8)
 if kind=='correlated':
  base=address(seed,(path[0],),d,'group');r=np.random.default_rng(int.from_bytes(hashlib.sha256(str((seed,path,d)).encode()).digest()[:8],'little'));base[r.choice(d,d//20,replace=False)]*=-1;return base
 raise ValueError('unknown key geometry')

def commitment(path,revision,pointer):
 require(type(revision)is int and revision>=0 and type(pointer)is int and pointer>=0,'bounded revision/pointer');return hashlib.sha256(json.dumps(['lane.hdc.source-pointer.v1',path,revision,pointer],separators=(',',':')).encode()).digest()

class Memory:
 def __init__(self,seed,book,kind):
  self.seed=seed;self.book=np.asarray(book,dtype=np.int8).copy();require(self.book.ndim==2 and len(self.book)>1 and np.all(abs(self.book)==1),'finite bipolar book');self.kind=kind;self.d=self.book.shape[1];self.trace=np.zeros(self.d,dtype=np.int16);self.directory={};self.tomb={}
 def _bind(self,path,p):
  require(type(p)is int and 0<=p<len(self.book),'current pointer index');return key(self.seed,path,self.d,self.kind)*self.book[p]
 def _delta(self,x):
  z=self.trace.astype(np.int32)+x;require(np.max(z)<=32767 and np.min(z)>=-32768,'bounded counters');return z.astype(np.int16)
 def insert(self,path,rev,p):
  require(path not in self.directory and rev>self.tomb.get(path,-1),'current source');z=self._delta(self._bind(path,p));e=commitment(path,rev,p);self.trace=z;self.directory[path]=(rev,e)
 def current(self,path,rev,p):require(self.directory.get(path)==(rev,commitment(path,rev,p)),'exact current proof')
 def replace(self,path,rev,p,new_rev,new_p):
  self.current(path,rev,p);require(new_rev>rev,'advance revision');z=self._delta(self._bind(path,new_p).astype(np.int32)-self._bind(path,p));e=commitment(path,new_rev,new_p);self.trace=z;self.directory[path]=(new_rev,e)
 def retract(self,path,rev,p,tomb):
  self.current(path,rev,p);require(tomb>rev,'advance tombstone');z=self._delta(-self._bind(path,p));self.trace=z;del self.directory[path];self.tomb[path]=tomb
 def verified(self,path,rev):
  row=self.directory.get(path)
  if row is None or row[0]!=rev:return None
  x=(self.book.astype(np.int32)@(key(self.seed,path,self.d,self.kind).astype(np.int32)*self.trace));p=int(x.argmax());return p if row[1]==commitment(path,rev,p)else None
