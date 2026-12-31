"""Persistent source-observed alias lifecycle; no factual or output authority."""
from dataclasses import dataclass,field
from hashlib import sha256
from bisect import bisect_left
import json
SHARDS=64
STATUSES=("observed","hypothesis","revoked")
def pin(x):
 if type(x)is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):raise ValueError("invalid digest")
 return x
def digest(x):return sha256(json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()
def atom(x):
 if type(x)is not str or not x or x!=x.strip().casefold():raise ValueError("invalid identity")
 return x
@dataclass(frozen=True,slots=True)
class Evidence:
 scope:str;role:str;alias:str;group:str;revision:int;status:str;canonical:str|None;source:str
 def __post_init__(self):
  for x in (self.scope,self.role,self.alias,self.group):atom(x)
  pin(self.source)
  if type(self.revision)is not int or self.revision<0 or self.status not in STATUSES:raise ValueError("invalid revision or status")
  if self.status=="revoked":
   if self.canonical is not None:raise ValueError("revocation contains canonical")
  else:atom(self.canonical)
 @property
 def key(self):return self.scope,self.role,self.alias
 @property
 def as_row(self):return [*self.key,self.group,self.revision,self.status,self.canonical,self.source]
@dataclass(frozen=True,slots=True)
class Bucket:
 key:tuple[str,str,str]
 supports:tuple[Evidence,...]
 status:str
 canonical:str|None
 @classmethod
 def build(cls,key,supports):
  s=tuple(sorted(supports,key=lambda r:r.group));vals={x.canonical for x in s if x.status=="observed"}
  return cls(key,s,"observed" if len(vals)==1 else "conflict" if vals else "unknown",next(iter(vals))if len(vals)==1 else None)
@dataclass(frozen=True,slots=True)
class Shard:
 keys:tuple[tuple[str,str,str],...]
 buckets:tuple[Bucket,...]
 sha:str
 @classmethod
 def build(cls,buckets):
  b=tuple(sorted(buckets,key=lambda x:x.key));return cls(tuple(x.key for x in b),b,digest([[r.as_row for r in x.supports]for x in b]))
EMPTY=Shard.build(())
def index(key):return int.from_bytes(sha256(("\0".join(key)).encode()).digest()[:2],"big")%SHARDS
@dataclass(frozen=True,slots=True)
class Memory:
 generation:int
 shards:tuple[Shard,...]
 sha:str
 _issued:tuple|None=field(default=None,init=False,repr=False,compare=False)
 @classmethod
 def _create(cls,*args):
  m=cls(*args);object.__setattr__(m,'_issued',(m.generation,m.shards,m.sha));return m
 def current(self):
  if self._issued is None:return False
  generation,owner,sha=self._issued
  return self.generation==generation and self.shards is owner and self.sha==sha
 @classmethod
 def initial(cls):
  s=(EMPTY,)*SHARDS;return cls._create(0,s,digest([0,[x.sha for x in s]]))
 def resolve(self,key,*,expected):
  if self.sha!=pin(expected) or not self.current():return ("stale",None)
  if type(key)is not tuple or len(key)!=3:raise ValueError("bad key")
  for x in key:atom(x)
  s=self.shards[index(key)];i=bisect_left(s.keys,key)
  if i==len(s.keys) or s.keys[i]!=key:return ("unknown",None)
  b=s.buckets[i];return b.status,b.canonical
 def revise(self,events,*,expected):
  if self.sha!=pin(expected) or not self.current():raise ValueError("stale owner")
  events=tuple(events)
  if any(type(x)is not Evidence for x in events):raise ValueError("untyped evidence")
  changed={};accepted=0
  for e in events:
   j=index(e.key)
   if j not in changed:changed[j]={b.key:{r.group:r for r in b.supports}for b in self.shards[j].buckets}
   m=changed[j].setdefault(e.key,{});prior=m.get(e.group)
   if prior is not None and prior==e:continue
   if prior is None and (e.revision!=0 or e.status=="revoked"):raise ValueError("invalid initial revision")
   if prior is not None and e.revision!=prior.revision+1:raise ValueError("out-of-order or conflicting replay")
   m[e.group]=e;accepted+=1
  if not accepted:return self
  s=list(self.shards)
  for j,m in changed.items():s[j]=Shard.build(Bucket.build(k,supports.values())for k,supports in m.items())
  s=tuple(s);g=self.generation+1;return Memory._create(g,s,digest([g,[x.sha for x in s]]))
