"""Research-only fixed-slot exact DHT posting revisions.

Initial strict native value/membership proof, immutable survivor identities,
explicit observed additions/evictions, new-record bind validation, full live
membership proof. No concurrent lock/ABA protection; no runtime permit.
"""
from __future__ import annotations
from dataclasses import replace
import math
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
from .packed_dht_scan import _records,pack,activity_mask
from .dht_read_window import _capture,current,_immutable_codes,ReadWindow

class DeltaPostingDHT:
    def __init__(self,dht,*,capacity=None,max_bytes=64*1024*1024,hybrid=False,reuse_immutable_receipt=False):
        rows=_records(dht);self.owner=dht;self.geometry=(dht.n_shards,dht.n_blocks,dht.block_len)
        self.capacity=dht.shard_capacity if capacity is None else capacity
        if type(self.capacity) is not int or not len(rows)<=self.capacity<=dht.shard_capacity or self.capacity<1:raise ValueError("invalid native slot capacity")
        self.max_bytes=max_bytes;self.hybrid=bool(hybrid);self.reuse_immutable_receipt=bool(reuse_immutable_receipt);self.ids=np.full(self.capacity,-1,dtype=np.int64);self.sal=np.zeros(self.capacity,dtype=np.float64);self.dg=np.zeros(self.capacity,dtype=np.int16)
        self.slots={};self.posts=[{} for _ in range(dht.n_shards)];self.receipt=_capture(dht,data_sha256(rows));self.updates=0
        for slot,(eid,codes,sal) in enumerate(rows):
            self.slots[eid]=slot;self.ids[slot]=eid;self.sal[slot]=sal;self.dg[slot]=activity_mask(codes[1],dht.block_len).bit_count()
            for s,key in self._keys(codes):
                a=self.posts[s].setdefault(key,np.zeros((self.capacity+7)//8,dtype=np.uint8));a[slot//8]|=np.uint8(1<<(slot%8))
        if self.hybrid:self.posts=[{k:self._compress(a) for k,a in p.items()} for p in self.posts]
        if self.storage()>max_bytes or not current(dht,self.receipt):raise ValueError("invalid initial native delta index")
    def _keys(self,codes):
        _,n,bl=self.geometry
        for s,code in enumerate(codes):
            pack(code,n,bl)
            if s==1:
                a=activity_mask(code,bl)
                for j in range(n):
                    if a&(1<<j):yield s,j
            else:
                for j,v in enumerate(code):yield s,(j,v)
    def _compress(self,a):
        slots=np.flatnonzero(np.unpackbits(a,count=self.capacity,bitorder="little"))
        if len(slots)*4<=a.nbytes:return (False,slots.astype(np.int32))
        return (True,a)
    def _dense(self,entry):
        if not self.hybrid:return entry.copy()
        kind,values=entry
        if kind:return values.copy()
        dense=np.zeros(self.capacity,dtype=np.uint8);dense[values]=1
        return np.packbits(dense,bitorder="little")
    def _storage(self,posts,ids,sal,dg):
        return ids.nbytes+sal.nbytes+dg.nbytes+sum((a[1].nbytes if self.hybrid else a.nbytes)+8 for p in posts for a in p.values())
    def storage(self):return self._storage(self.posts,self.ids,self.sal,self.dg)
    def fresh(self):return current(self.owner,self.receipt)
    def refresh(self,*,added,removed):
        d=self.owner
        if type(added) is not tuple or type(removed) is not tuple or len(set(added))!=len(added) or len(set(removed))!=len(removed) or not (added or removed):raise ValueError("explicit delta receipt required")
        if (d.n_shards,d.n_blocks,d.block_len)!=self.geometry or len(d.role_codes)!=len(self.receipt.roles) or any(a is not b for a,b in zip(d.role_codes,self.receipt.roles)):raise ValueError("native geometry/role changed")
        old={ep:(live,src) for ep,live,src in self.receipt.entries};new=set(d.episodes_vsa)
        if set(added)!=new-set(old) or set(removed)!=set(old)-new or len(new)>self.capacity or set(d.episode_slot_codes)!=new:raise ValueError("unbound native delta")
        for ep in new&set(old):
            if d.episodes_vsa[ep] is not old[ep][0] or d.episode_slot_codes[ep] is not old[ep][1]:raise ValueError("unobserved native survivor mutation")
        new_rows=[]
        for ep in added:
            if type(ep) is not int or ep<0:raise ValueError("invalid new identity")
            live=d.episodes_vsa[ep];src=d.episode_slot_codes[ep]
            if type(live) is not tuple or len(live)!=2 or not math.isfinite(live[1]) or len(src)!=d.n_shards or len(live[0])!=d.n_shards or any(d.bind(c,d.role_codes[s])!=live[0][s] for s,c in enumerate(src)):raise ValueError("invalid new binding")
            for c in src:pack(c,d.n_blocks,d.block_len)
            new_rows.append((ep,src,live[1]))
        # Identity receipt plus full current bucket membership proof. Chain is
        # a revision identity, not a canonical full-state cryptographic hash.
        chain=data_sha256((self.receipt.receipt_sha256,tuple(new_rows),removed,d.next_ep_id))
        if self.reuse_immutable_receipt:
            # Surviving immutable native tuples were validated at admission;
            # exact identity is already required above. Validate each new
            # tuple once, and retain full live bucket proof before/after.
            for ep in added:
                live=d.episodes_vsa[ep];src=d.episode_slot_codes[ep]
                if (type(live[1]) is not float or not _immutable_codes(src,d.n_blocks,d.n_shards)
                    or not _immutable_codes(live[0],d.n_blocks,d.n_shards)):
                    raise ValueError("immutable canonical new native receipt required")
            entries=tuple((ep,*old[ep]) if ep in old else (ep,d.episodes_vsa[ep],d.episode_slot_codes[ep]) for ep in sorted(new))
            receipt=ReadWindow(self.geometry,d,self.receipt.roles,entries,chain)
        else:receipt=_capture(d,chain)
        if not current(d,receipt):raise ValueError("unknown or incomplete native membership")
        ids=self.ids.copy();sal=self.sal.copy();dg=self.dg.copy();slots=self.slots.copy();posts=[p.copy() for p in self.posts];changed=set()
        def edit(s,key,slot,on):
            item=(s,key);p=posts[s]
            if item not in changed:
                p[key]=self._dense(p[key]) if key in p else np.zeros((self.capacity+7)//8,dtype=np.uint8);changed.add(item)
            a=p[key];bit=np.uint8(1<<(slot%8))
            if on:a[slot//8]|=bit
            else:a[slot//8]&=np.uint8(~bit)
        for ep in removed:
            slot=slots.pop(ep);ids[slot]=-1;sal[slot]=0;dg[slot]=0
            for s,key in self._keys(old[ep][1]):edit(s,key,slot,False)
        for ep,src,w in new_rows:
            free=np.flatnonzero(ids<0)
            if not len(free):raise ValueError("slot budget exhausted")
            slot=int(free[0]);slots[ep]=slot;ids[slot]=ep;sal[slot]=w;dg[slot]=activity_mask(src[1],d.block_len).bit_count()
            for s,key in self._keys(src):edit(s,key,slot,True)
        for s,key in changed:
            if not posts[s][key].any():del posts[s][key]
            elif self.hybrid:posts[s][key]=self._compress(posts[s][key])
        storage=self._storage(posts,ids,sal,dg)
        if storage>self.max_bytes or not current(d,receipt):raise ValueError("delta index exceeds budget or native changed")
        self.ids,self.sal,self.dg,self.slots,self.posts,self.receipt=ids,sal,dg,slots,posts,receipt;self.updates+=1
        return dict(added=len(added),removed=len(removed),changed_keys=len(changed),storage=storage)
    def retrieve(self,query,top_k=5):
        d,n,bl=self.geometry;size=self.capacity
        if len(query)!=d or type(top_k) is not int or top_k<1:raise ValueError("invalid native query")
        scores=np.zeros(size,dtype=np.float64);hits=np.zeros(size,dtype=np.int16);active=self.ids>=0
        for s,code in enumerate(query):
            pack(code,n,bl);count=np.zeros(size,dtype=np.int16)
            if s==1:
                a=activity_mask(code,bl);keys=[j for j in range(n) if a&(1<<j)]
            else:keys=list(enumerate(code))
            for key in keys:
                if key in self.posts[s]:
                    entry=self.posts[s][key]
                    if self.hybrid:
                        kind,values=entry
                        if kind:count+=np.unpackbits(values,count=size,bitorder="little")
                        else:count[values]+=1
                    else:count+=np.unpackbits(entry,count=size,bitorder="little")
            if s==1:
                union=a.bit_count()+self.dg-count;sim=np.divide(count,union,out=np.zeros(size,dtype=np.float64),where=union>0)
            else:sim=count.astype(np.float64)/n
            ok=(sim>=.25)&active;scores[ok]+=sim[ok]*(1.+.05*self.sal[ok]);hits[ok]+=1
        ix=np.flatnonzero(hits);ix=ix[np.lexsort((self.ids[ix],-scores[ix]))[:top_k]]
        return dict(top_episode_ids=[int(self.ids[i]) for i in ix],top_scores=[round(float(scores[i])/d,4) for i in ix],top_shard_hits=[int(hits[i]) for i in ix],execution_permitted=False)
    def retrieve_window(self,queries,top_k=5):
        if not self.fresh():raise ValueError("stale native delta window")
        out=[self.retrieve(q,top_k) for q in queries]
        if not self.fresh():raise ValueError("native delta owner changed")
        return out
