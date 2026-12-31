"""Persistent deterministic Merkle treap over the same alias evidence lifecycle."""
from dataclasses import dataclass,field
from hashlib import sha256
from experiments.knowledge_core_unification.purple_vsa2_alias_evidence_lifecycle_p318.memory import Evidence,Bucket,pin,atom,digest
EMPTY=digest([])
@dataclass(frozen=True,slots=True)
class Node:
 bucket:Bucket
 priority:int
 left:'Node|None'
 right:'Node|None'
 sha:str
 bucket_sha:str
def priority(key):return int.from_bytes(sha256(('\0'.join(key)).encode()).digest()[:8],'big')
def make(b,l=None,r=None,*,p=None,bh=None):
 p=priority(b.key)if p is None else p;bh=digest([x.as_row for x in b.supports])if bh is None else bh
 return Node(b,p,l,r,sha256(bytes.fromhex(bh)+bytes.fromhex(l.sha if l else EMPTY)+bytes.fromhex(r.sha if r else EMPTY)).hexdigest(),bh)
def rank(n):return n.priority,n.bucket.key
def remade(n,l,r):return make(n.bucket,l,r,p=n.priority,bh=n.bucket_sha)
def insert(n,b):
 if n is None:return make(b)
 if b.key==n.bucket.key:return make(b,n.left,n.right,p=n.priority)
 if b.key<n.bucket.key:
  l=insert(n.left,b);n=remade(n,l,n.right)
  if rank(l)<rank(n):return remade(l,l.left,remade(n,l.right,n.right))
  return n
 r=insert(n.right,b);n=remade(n,n.left,r)
 if rank(r)<rank(n):return remade(r,remade(n,n.left,r.left),r.right)
 return n
def lookup(n,key):
 while n:
  if key==n.bucket.key:return n.bucket
  n=n.left if key<n.bucket.key else n.right
 return None
def bulk(bs):
 # Linear Cartesian tree from sorted keys; local temporary stack only.
 bs=sorted(bs,key=lambda x:x.key);left=[-1]*len(bs);right=[-1]*len(bs);stack=[];ps=[(priority(b.key),b.key)for b in bs]
 for i in range(len(bs)):
  last=-1
  while stack and ps[stack[-1]]>ps[i]:last=stack.pop()
  if stack:right[stack[-1]]=i
  left[i]=last;stack.append(i)
 if not stack:return None
 root=stack[0]
 def build(i):
  if i<0:return None
  return make(bs[i],build(left[i]),build(right[i]),p=ps[i][0])
 return build(root)
@dataclass(frozen=True,slots=True)
class Memory:
 generation:int
 root:Node|None
 sha:str
 _issued:tuple|None=field(default=None,init=False,repr=False,compare=False)
 @classmethod
 def _create(cls,*args):
  m=cls(*args);object.__setattr__(m,'_issued',(m.generation,m.root,m.sha));return m
 def current(self):
  if self._issued is None:return False
  generation,owner,sha=self._issued
  return self.generation==generation and self.root is owner and self.sha==sha
 @classmethod
 def initial(cls):return cls._create(0,None,digest([0,EMPTY]))
 def resolve(self,key,*,expected):
  if self.sha!=pin(expected) or not self.current():return ('stale',None)
  if type(key)is not tuple or len(key)!=3:raise ValueError('bad key')
  for x in key:atom(x)
  b=lookup(self.root,key);return ('unknown',None)if b is None else (b.status,b.canonical)
 def revise(self,events,*,expected):
  if self.sha!=pin(expected) or not self.current():raise ValueError('stale owner')
  events=tuple(events)
  if any(type(x)is not Evidence for x in events):raise ValueError('untyped evidence')
  changed={};accepted=0
  for e in events:
   if e.key not in changed:
    b=lookup(self.root,e.key);changed[e.key]={r.group:r for r in b.supports}if b else {}
   m=changed[e.key];prior=m.get(e.group)
   if prior is not None and prior==e:continue
   if prior is None and (e.revision!=0 or e.status=='revoked'):raise ValueError('invalid initial revision')
   if prior is not None and e.revision!=prior.revision+1:raise ValueError('out-of-order or conflicting replay')
   m[e.group]=e;accepted+=1
  if not accepted:return self
  bs=[Bucket.build(k,v.values())for k,v in changed.items()]
  root=self.root
  if root is None:root=bulk(bs)
  else:
   for b in sorted(bs,key=lambda x:x.key):root=insert(root,b)
  g=self.generation+1;return Memory._create(g,root,digest([g,root.sha if root else EMPTY]))
