"""Disposable DHT planner: current protection demotion is not episode erasure."""
from collections import Counter
from native_dht_window import require,canonical
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from hmce_retention_qualification import CurrentHMCEGroups,RetentionReceipt
class RevisionRetention:
 def __init__(self,owner,qualifier,recent=16,unqualified_cap=8,revalidate=True):
  require(type(owner)is SBCVSAShardedHippocampus and not owner.episodes_vsa and type(qualifier)is CurrentHMCEGroups and type(revalidate)is bool and 0<recent<owner.shard_capacity and 0<unqualified_cap<owner.shard_capacity,'fresh owner and scoped source qualifier');self.owner=owner;self.qualifier=qualifier;self.recent=recent;self.cap=unqualified_cap;self.revalidate=revalidate;self.groups={};self.receipts={};self.demoted=set();self.evicted=[];self.refusals=0;self.pressure=0
 def refresh(self):
  h=self.owner;require(set(h.episodes_vsa)==set(self.groups),'current native episode inventory');before=canonical(h)[0];lost=[]
  if self.revalidate:
   for eid,q in tuple(self.receipts.items()):
    if not self.qualifier.current(q):
     self.groups[eid]=-2;del self.receipts[eid];self.demoted.add(eid);lost.append(eid)
  require(canonical(h)[0]==before,'protection refresh altered native historical state');return tuple(sorted(lost))
 def _evict(self,eid):self.owner._evict_episode(eid);del self.groups[eid];self.receipts.pop(eid,None);self.evicted.append(eid)
 def store(self,codes,salience,receipt):
  h=self.owner;require(receipt is None or type(receipt)is RetentionReceipt,'explicit source receipt');h._validate_episode_write(codes,float(salience),.1,None);self.refresh();ok=receipt is not None and self.qualifier.current(receipt);g=receipt.group_id if ok else -1;stale=sorted(i for i,v in self.groups.items()if v==-2);unknown=sorted(i for i,v in self.groups.items()if v==-1);known=sorted(i for i,v in self.groups.items()if v>=0);old=known[:-self.recent] if len(known)>self.recent else []
  if not ok and len(unknown)>=self.cap:self._evict(unknown[0])
  elif len(self.groups)==h.shard_capacity:
   if stale:x=stale[0]
   elif ok and unknown:x=unknown[0]
   else:
    c=Counter(self.groups.values());c[g]+=1;redundant=[i for i in old if c[self.groups[i]]>1]
    if redundant:x=min(redundant,key=lambda i:(-c[self.groups[i]],h.episodes_vsa[i][1],i))
    elif not ok:
     if unknown:x=unknown[0]
     else:self.refusals+=1;return None
    else:self.pressure+=1;x=min(old or known,key=lambda i:(h.episodes_vsa[i][1],i))
   self._evict(x)
  eid=h.store_composite_episode(codes,salience=float(salience),concepts=[f'qualified-group:{g}']if ok else None);self.groups[eid]=g
  if ok:self.receipts[eid]=receipt
  require(set(h.episodes_vsa)==set(self.groups),'native current retained source inventory');return eid
 def verify(self):
  h=self.owner;ids=set(h.episodes_vsa);require(ids==set(self.groups)==set(h.episode_slot_codes),'exact native inventory');require(set(self.receipts)=={i for i,v in self.groups.items()if v>=0},'protection receipt inventory');require(all(i in ids and all(j in ids for j in v)for i,v in h.ppr_adj.items()),'stale graph');require(all(i in ids for shard in h.shard_buckets for bucket in shard.values()for i,_,_ in bucket),'stale bucket');require(all(i in ids for v in h.concept_to_episodes.values()for i in v),'stale concept');return dict(residents=len(ids),protected=len(self.receipts),stale_historical=sum(g==-2 for g in self.groups.values()),demoted_total=len(self.demoted),demoted_evicted=sum(i in self.demoted for i in self.evicted),evictions=len(self.evicted),refusals=self.refusals,pressure=self.pressure)
