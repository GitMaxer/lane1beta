"""Read-only actual native physiological DHT resident retrieval audit.
No synthetic stores, no semantic/trace answer authority, no fake episode IDs.
"""
from collections import Counter
from native_flat_scope import require,pin
from native_dht_window import NativeDHTWindow

def audit(core):
 root=pin(core)
 try:return _strict_audit(core,root)
 except (ValueError,RuntimeError) as e:
  require(pin(core)==root,"DHT diagnostic refusal changed actual owner")
  return dict(status="refused",reason=str(e),owner_restored=True,actual_owner_sha_before=root)

def _strict_audit(core,root):
 hippo=getattr(core.life,'hippo',None);episodic=getattr(hippo,'episodic',None);owner=getattr(episodic,'vsa_dht',None)
 if owner is None:return dict(status='unavailable',owner_restored=True)
 if not owner.episodes_vsa:return dict(status='empty_native_DHT',owner_restored=pin(core)==root)
 ids=sorted(owner.episodes_vsa);selected=ids if len(ids)<=128 else [ids[i*(len(ids)-1)//127]for i in range(128)]
 window=NativeDHTWindow(owner,validator='vectorized');queries=tuple(tuple(owner.episode_slot_codes[e][s%len(owner.episode_slot_codes[e])]for s in range(owner.n_shards))for e in selected)
 a=window.query(owner,queries,mode='bitmap');b=window.query(owner,queries,mode='scan');require(a.rows==b.rows and a.receipts==b.receipts,'actual resident window parity')
 rows=[]
 for ep,q,hits in zip(selected,queries,a.rows,strict=True):
  ls=owner.retrieve_multiprobe(list(q),ca1_mismatch=.8,top_k=5)['top_episode_ids'];exact=[h[0]for h in hits]
  rows.append(dict(ep_id=ep,top_exact=exact,top_lsh=ls,source_in_exact=ep in exact,source_in_lsh=ep in ls,exact_top1=bool(exact and ep==exact[0]),lsh_top1=bool(ls and ep==ls[0]),receipt=a.receipts[len(rows)]))
 counts=[Counter(owner.episode_slot_codes[e][s%len(owner.episode_slot_codes[e])]for e in ids)for s in range(owner.n_shards)]
 window.close();require(pin(core)==root,'actual native DHT read mutated owner')
 return dict(status='complete',resident_count=len(ids),queried=len(rows),actual_owner_sha_before=root,source_sha=a.source_sha,owner_restored=True,shard_distinct_codes=[len(c)for c in counts],shard_collision_pairs=[sum(v*(v-1)//2 for v in c.values())for c in counts],validation_s=a.validation_seconds,bitmap_scoring_s=a.scoring_seconds,scan_scoring_s=b.scoring_seconds,rows=rows)
