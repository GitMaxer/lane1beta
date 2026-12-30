"""Disposable native SBC DHT retention policy; source group explicitly supplied."""
from collections import Counter
from native_dht_window import require
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
MODES=('fifo','salience','stratified')
class Retention:
 def __init__(self,owner,mode,recent=16):
  require(type(owner)is SBCVSAShardedHippocampus and mode in MODES and type(recent)is int and 0<=recent<owner.shard_capacity,'bounded disposable DHT setup');self.owner=owner;self.mode=mode;self.recent=recent;self.groups={};self.evicted=[];require(not owner.episodes_vsa,'fresh disposable owner')
 def choose(self,new_group):
  h=self.owner;ids=tuple(h.episodes_vsa);require(set(ids)==set(self.groups),'actual source group inventory');candidates=sorted(ids)[:-self.recent] if self.recent else sorted(ids);require(candidates,'no unprotected resident');counts=Counter(self.groups.values())
  if self.mode=='salience':return min(candidates,key=lambda i:(h.episodes_vsa[i][1],i))
  # Include new group's new observation in post-insertion representation.
  counts[new_group]+=1;redundant=[i for i in candidates if counts[self.groups[i]]>1]
  q=redundant or candidates
  return min(q,key=lambda i:(-counts[self.groups[i]],h.episodes_vsa[i][1],i))
 def store(self,codes,salience,group):
  h=self.owner;require(type(group)is int and group>=0 and set(h.episodes_vsa)==set(self.groups),'explicit source group');h._validate_episode_write(codes,float(salience),.1,None)
  if len(h.episodes_vsa)==h.shard_capacity and self.mode!='fifo':
   x=self.choose(group);h._evict_episode(x);del self.groups[x];self.evicted.append(x)
  before=set(h.episodes_vsa);i=h.store_composite_episode(codes,salience=float(salience),ca1_mismatch=.1,concepts=[f'group:{group}']);gone=before-set(h.episodes_vsa)
  for x in gone:del self.groups[x];self.evicted.append(x)
  require(i not in self.groups,'native ID not fresh');self.groups[i]=group;require(set(h.episodes_vsa)==set(self.groups),'native current retained source inventory');return i
 def verify(self):
  h=self.owner;ids=set(h.episodes_vsa);require(ids==set(self.groups)==set(h.episode_slot_codes),'exact resident source inventory');require(len(ids)<=h.shard_capacity,'bounded capacity')
  require(all(i in ids and all(j in ids for j in v)for i,v in h.ppr_adj.items()),'stale graph edge')
  require(all(ep in ids for shard in h.shard_buckets for bucket in shard.values()for ep,_,_ in bucket),'stale bucket entry')
  require(all(ep in ids for xs in h.concept_to_episodes.values()for ep in xs),'stale concept-to-episode link')
  return dict(residents=len(ids),groups=len(set(self.groups.values())),evictions=len(self.evicted))
