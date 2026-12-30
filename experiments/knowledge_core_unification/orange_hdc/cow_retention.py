"""Read-only protected COW stage for exact pinned native SBC store/evict."""
import hashlib,inspect
from pathlib import Path
from types import MappingProxyType
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from transactional_retention import TransactionalRetention,FIELDS,require,full_pin
NATIVE_SHA='9060a939a546543c93a003db1d8f7f36d62513adcb98dcffcb9a904fb019055a'

def check_native():require(hashlib.sha256(Path(inspect.getsourcefile(SBCVSAShardedHippocampus)).read_bytes()).hexdigest()==NATIVE_SHA,'exact pinned native mutation source')

def stage_cow(h,codes,group,evict):
 check_native();require(type(h)is SBCVSAShardedHippocampus and set(vars(h))==FIELDS and (evict is None or evict in h.episodes_vsa),'exact detached native staging owner');require(group is None or type(group)is int,'single supplied concept');s=object.__new__(type(h));s.__dict__=dict(vars(h));track=[]
 # Shared native mutable values are never exposed mutable in the stage.
 s.role_codes=tuple(h.role_codes);s.shard_counts=list(h.shard_counts);s.episodes_vsa=dict(h.episodes_vsa);s.episode_slot_codes=dict(h.episode_slot_codes)
 affected=set();buckets=[]
 for i,sh in enumerate(h.shard_buckets):
  c=codes[i%len(codes)];b=h._lsh_bucket(c);b2=(c[4]*131+c[5]*37+c[6]*7+c[7])%h.n_lsh_buckets
  affected.update(x[0]for x in sh.get(b,())[-9:]);d={}
  for k,v in sh.items():
   if k in(b,b2):d[k]=list(v)
   else:q=tuple(v);d[k]=q;track.append((d,k,q,v))
  buckets.append(d)
 s.shard_buckets=buckets
 if h._last_stored_ep_id is not None:affected.add(h._last_stored_ep_id)
 concept=f'qualified-group:{group}'if group is not None else None
 if concept is not None:affected.update(h.concept_to_episodes.get(concept,())[-9:])
 source_touched=set(affected);incoming_touched=set(affected)
 if evict is not None:
  source_touched.update(h._ppr_incoming.get(evict,set())if h._ppr_incoming is not None else (k for k,v in h.ppr_adj.items()if evict in v));incoming_touched.update(h.ppr_adj.get(evict,{}))
 d={}
 for k,v in h.ppr_adj.items():
  if k in source_touched:d[k]=dict(v)
  else:q=MappingProxyType(v);d[k]=q;track.append((d,k,q,v))
 s.ppr_adj=d
 if h._ppr_incoming is not None:
  d={}
  for k,v in h._ppr_incoming.items():
   if k in incoming_touched:d[k]=set(v)
   else:q=frozenset(v);d[k]=q;track.append((d,k,q,v))
  s._ppr_incoming=d
 d={}
 for k,v in h.concept_to_episodes.items():
  if k==concept:d[k]=list(v)
  else:q=tuple(v);d[k]=q;track.append((d,k,q,v))
 s.concept_to_episodes=d;d={}
 for k,v in h.episode_to_concepts.items():q=tuple(v);d[k]=q;track.append((d,k,q,v))
 s.episode_to_concepts=d;s.concept_adj=MappingProxyType({k:MappingProxyType(v)for k,v in h.concept_adj.items()})
 def finalize():
  for d,k,q,v in track:
   if d.get(k)is q:d[k]=v
  s.role_codes=h.role_codes;s.concept_adj=h.concept_adj
 return s,finalize

class CopyOnWriteRetention(TransactionalRetention):
 def _stage(self,h,codes,group,evict):return stage_cow(h,codes,group,evict)
 def _demote(self,g,r,c):
  lost=[];seen={}
  for i,q in tuple(r.items()):
   require(q.observation.adapter is self.seal,'foreign resident source proof');key=id(q)
   if key not in seen:seen[key]=(q,self.qualifier.current(q))
   else:require(seen[key][0]is q,'exact receipt identity collision')
   if not seen[key][1]:g[i]=-2;del r[i];c['demoted_total']+=1;lost.append(i)
  return tuple(sorted(lost))
 def _all_current(self,receipts):
  seen={}
  for q in receipts.values():
   key=id(q)
   if key not in seen:seen[key]=(q,self.qualifier.current(q))
   else:require(seen[key][0]is q,'exact receipt identity collision')
   if not seen[key][1]:return False
  return True
