"""Read-only actual native DHT recall interception; original return unchanged."""
from contextlib import contextmanager
from unittest.mock import patch
from native_dht_window import NativeDHTWindow
from native_flat_scope import require
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

class LiveDHTShadow:
 def __init__(self,core,bridge,cap=128):
  require(type(cap)is int and 1<=cap<=512,'bounded native shadow');self.core=core;self.bridge=bridge;self.cap=cap;self.rows=[];self.empty=0;self.extra=0
 def _episodic(self):return getattr(getattr(self.core.life,'hippo',None),'episodic',None)
 def _source_matches(self,episodic,sid):
  q=self.bridge.declared[sid];ids=tuple(self.core.encode_text(q.prompt));source={tuple(self.core.encode_text(z.prompt)):z for z in self.bridge.declared.values()if z.operation=='partner'};exact=[];slot=[]
  for ep in episodic.episodes:
   if len(ep)<=5 or type(ep[5])is not dict:continue
   p=ep[5];eid=p.get('dht_episode_id');key=p.get('key')
   if type(eid)is not int or eid not in episodic.vsa_dht.episodes_vsa or type(key)is not str or ':-1:' not in key:continue
   # Read source prompt prefix only, never inspect response ID suffix.
   first=key.split(':-1:',1)[0]
   try:tokens=tuple(int(s)for s in first.split(':'))
   except ValueError:continue
   if tokens==ids:exact.append(eid)
   z=source.get(tokens)
   if z is not None and (z.key,z.context.literal,z.operation)==(q.key,q.context.literal,q.operation):slot.append(eid)
  return tuple(sorted(set(exact))),tuple(sorted(set(slot)))
 @contextmanager
 def scope(self):
  original=SBCVSAShardedHippocampus.retrieve_multiprobe
  def observed(owner,query_slot_codes,ca1_mismatch=.25,top_k=5):
   result=original(owner,query_slot_codes,ca1_mismatch,top_k)
   ep=self._episodic();call=self.bridge.active
   if ep is None or owner is not ep.vsa_dht or call is None:return result
   if not owner.episodes_vsa:self.empty+=1;return result
   if len(self.rows)>=self.cap:self.extra+=1;return result
   sid=call.source_id;query=tuple(tuple(query_slot_codes[s%len(query_slot_codes)])for s in range(owner.n_shards));w=NativeDHTWindow(owner,validator='vectorized');r=w.query(owner,(query,),top_k=top_k);w.close();native=tuple(result['top_episode_ids']);exact=tuple(z[0]for z in r.rows[0]);source_ids,slot_ids=self._source_matches(ep,sid)
   self.rows.append(dict(source=sid,tick=int(self.core.chemistry.tick),resident_count=len(owner.episodes_vsa),query=query,source_sha=r.source_sha,receipt=r.receipts[0],native=native,exact=exact,exact_source_ids=source_ids,declared_slot_ids=slot_ids,native_source_hit=bool(set(native)&set(source_ids)),exact_source_hit=bool(set(exact)&set(source_ids)),native_slot_hit=bool(set(native)&set(slot_ids)),exact_slot_hit=bool(set(exact)&set(slot_ids)),top_overlap=len(set(native)&set(exact)),native_probes=result['n_probes_used'],native_inspected=result['inspected_records']))
   return result
  with patch.object(SBCVSAShardedHippocampus,'retrieve_multiprobe',observed):yield self
