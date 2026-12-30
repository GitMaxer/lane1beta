"""Disposable source-qualified retention policy (no actual source authentication)."""
from collections import Counter
from native_dht_window import require
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class QualifiedRetention:
 def __init__(self,owner,recent=32,unqualified_cap=16):
  require(type(owner)is SBCVSAShardedHippocampus and not owner.episodes_vsa and type(recent)is int and type(unqualified_cap)is int and 0<recent<owner.shard_capacity and 0<unqualified_cap<owner.shard_capacity,'bounded fresh owner');self.owner=owner;self.recent=recent;self.cap=unqualified_cap;self.groups={};self.evicted=[];self.refusals=0;self.pressure=0
 def _evict(self,x):self.owner._evict_episode(x);del self.groups[x];self.evicted.append(x)
 def store(self,codes,salience,group,qualified):
  h=self.owner;require(type(qualified)is bool and type(group)is int and group>=0 and set(h.episodes_vsa)==set(self.groups),'current explicit source group status');h._validate_episode_write(codes,float(salience),.1,None);g=group if qualified else -1;unknown=sorted(i for i,v in self.groups.items()if v==-1);known=sorted(i for i,v in self.groups.items()if v!=-1);old=known[:-self.recent] if len(known)>self.recent else []
  if not qualified and len(unknown)>=self.cap:self._evict(unknown[0])
  elif len(self.groups)==h.shard_capacity:
   if qualified and unknown:x=unknown[0]
   else:
    count=Counter(self.groups.values());count[g]+=1;redundant=[i for i in old if count[self.groups[i]]>1]
    if redundant:x=min(redundant,key=lambda i:(-count[self.groups[i]],h.episodes_vsa[i][1],i))
    elif not qualified:
     if unknown:x=unknown[0]
     else:self.refusals+=1;return None
    else:
     self.pressure+=1;q=old or known;require(q,'no eviction candidates');x=min(q,key=lambda i:(h.episodes_vsa[i][1],i))
   self._evict(x)
  i=h.store_composite_episode(codes,salience=float(salience),ca1_mismatch=.1,concepts=[f'qualified-group:{group}']if qualified else None);self.groups[i]=g;require(set(h.episodes_vsa)==set(self.groups),'actual source inventory');return i
 def verify(self):
  h=self.owner;ids=set(h.episodes_vsa);require(ids==set(self.groups)==set(h.episode_slot_codes),'exact inventory');require(len(ids)<=h.shard_capacity and sum(v==-1 for v in self.groups.values())<=self.cap,'bounded unqualified memory');require(all(i in ids and all(j in ids for j in v)for i,v in h.ppr_adj.items()),'stale graph');require(all(ep in ids for shard in h.shard_buckets for bucket in shard.values()for ep,_,_ in bucket),'stale bucket');require(all(ep in ids for xs in h.concept_to_episodes.values()for ep in xs),'stale concept');return dict(residents=len(ids),groups=len(set(v for v in self.groups.values()if v!=-1)),evictions=len(self.evicted),refusals=self.refusals,pressure=self.pressure,unqualified=sum(v==-1 for v in self.groups.values()))
