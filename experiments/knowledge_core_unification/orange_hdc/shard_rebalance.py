"""Single-owner exact detached shard relocation with caller-provided pointer proofs."""
from dataclasses import dataclass
import hashlib,json
import numpy as np
from sharded_walsh_memory import ShardedWalsh,Entry
from source_key_capacity import commitment
from osc_recognition import require

@dataclass(frozen=True,slots=True)
class Move:
 path:tuple
 revision:int
 old:int
 new:int
 digest:bytes
@dataclass(frozen=True,slots=True)
class Plan:
 owner:object
 root:str
 moves:tuple

def state_pin(s):
 h=hashlib.sha256(b'lane.hdc.shard-state.v1\0');header=[s.book.seed,s.book.d,s.book.vocab,s.shards,s.policy,s.cap,[[list(k),e.revision,e.shard,e.digest.hex()]for k,e in sorted(s.directory.items())],[[list(k),v]for k,v in sorted(s.tomb.items())]];h.update(json.dumps(header,separators=(',',':'),allow_nan=False).encode());h.update(s.book.masks.tobytes());h.update(s.counters.astype('<i2',copy=False).tobytes());h.update(s.loads.astype('<i4',copy=False).tobytes());return h.hexdigest()

def propose(s,maximum=512):
 require(type(s)is ShardedWalsh and type(maximum)is int and 0<=maximum<=512,'bounded relocation');loads=s.loads.astype(np.int64).copy();rows=[]
 # Current receipt metadata only; no lossy read or target pointer.
 for path,e in sorted(s.directory.items(),key=lambda z:(-int(s.loads[z[1].shard]),z[0])):
  if len(rows)>=maximum:break
  a,b=s._choices(path);require(e.shard in(a,b),'owned shard route');other=b if e.shard==a else a
  if loads[e.shard]-loads[other]<2 or (s.cap is not None and loads[other]>=s.cap):continue
  rows.append(Move(path,e.revision,e.shard,other,e.digest));loads[e.shard]-=1;loads[other]+=1
 return Plan(s,state_pin(s),tuple(rows))

def apply(s,plan,proofs,*,fail_before_publish=False):
 require(type(s)is ShardedWalsh and type(plan)is Plan and plan.owner is s and plan.root==state_pin(s)and type(plan.moves)is tuple and 0<=len(plan.moves)<=512,'current exact owner plan');require(type(proofs)is dict and set(proofs)=={m.path for m in plan.moves}and len(proofs)==len(plan.moves),'complete unique current source proofs');loads=s.loads.astype(np.int64).copy();deltas={};entries={}
 for m in plan.moves:
  require(type(m)is Move and m.path in s.directory and m.old!=m.new and m.old in s._choices(m.path)and m.new in s._choices(m.path),'owned exact relocation');e=s.directory[m.path];require((e.revision,e.shard,e.digest)==(m.revision,m.old,m.digest),'current source receipt');proof=proofs[m.path];require(type(proof)is tuple and len(proof)==2 and proof[0]==m.revision and type(proof[0])is int and type(proof[1])is int and m.digest==commitment(m.path,*proof),'independent current pointer proof');require(loads[m.old]-loads[m.new]>=2 and (s.cap is None or loads[m.new]<s.cap),'current balanced move');v=s._bind(m.path,proof[1]).astype(np.int32)
  for i,sign in((m.old,-1),(m.new,1)):
   if i not in deltas:deltas[i]=np.zeros(s.book.d,dtype=np.int32)
   deltas[i]+=sign*v
  loads[m.old]-=1;loads[m.new]+=1;entries[m.path]=Entry(m.revision,m.new,m.digest)
 staged={}
 for i,d in deltas.items():staged[i]=s._delta(i,d)
 require(np.all(loads>=0)and int(loads.sum())==len(s.directory)and np.max(loads)<2**31,'bounded staged loads');require(state_pin(s)==plan.root,'unchanged owner before publish');require(not fail_before_publish,'injected prepublish failure');before=s.loads.copy()
 # All failure-producing validation and allocations above. Single-threaded detached scope.
 for i,z in staged.items():s.counters[i]=z
 s.loads[:]=loads;s.directory.update(entries);return dict(moved=len(entries),touched=len(staged),old_max=int(before.max()),new_max=int(s.loads.max()),root=state_pin(s))
