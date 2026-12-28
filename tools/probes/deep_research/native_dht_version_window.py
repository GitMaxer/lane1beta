"""Detached, exact full-resident DHT query windows with scoped revision receipts.

No approximate LSH replacement, native write hook, factual truth/protection of
historical episodes, external concurrent writer or execution permit. Caller
must own the quiescent native DHT exclusively for capture/read/refresh. Exact
identity and allocator checks conservatively detect ordinary mutations; ABA
that restores the same references/counters remains outside this contract.
"""
from __future__ import annotations
from dataclasses import dataclass
import heapq,math,re,secrets,struct
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus as DHT
from ziwago.organism.trainer_handoff import data_sha256

STOCK={name:getattr(DHT,name) for name in ('block_similarity','bind','_lsh_bucket','_current_bucket_entry','_validate_next_episode_id','store_composite_episode','_evict_episode')}
PIN=re.compile('[0-9a-f]{64}\\Z')
MAX_RESIDENTS=9600;MAX_SYMBOLS=4_000_000;MAX_INDEX_BYTES=64*1024*1024;MAX_QUERIES=4096;MAX_HITS=262144


def _limit(x,lo,hi,name):
    if type(x) is not int or not lo<=x<=hi:raise ValueError('DHT '+name+' budget/geometry')
    return x


def _scope(x):return type(x) is str and PIN.fullmatch(x) is not None


@dataclass(frozen=True,slots=True)
class WindowLimits:
    max_residents:int=MAX_RESIDENTS
    max_symbols:int=MAX_SYMBOLS
    max_index_bytes:int=MAX_INDEX_BYTES
    max_queries:int=MAX_QUERIES
    max_hits:int=MAX_HITS
    def __post_init__(self):
        for k,cap in (('max_residents',MAX_RESIDENTS),('max_symbols',MAX_SYMBOLS),('max_index_bytes',MAX_INDEX_BYTES),('max_queries',MAX_QUERIES),('max_hits',MAX_HITS)):_limit(getattr(self,k),1,cap,k)


def _stock(d):
    return type(d) is DHT and all(getattr(getattr(d,n,None),'__func__',None) is f for n,f in STOCK.items())


def _geom(d):
    if not _stock(d):raise ValueError('DHT exact stock owner required')
    return (_limit(d.n_shards,1,4,'shards'),_limit(d.n_blocks,8,256,'blocks'),_limit(d.block_len,1,256,'block length'),_limit(d.shard_capacity,1,MAX_RESIDENTS,'capacity'),_limit(d.n_lsh_buckets,1,65536,'LSH buckets'))


def _code(c,n,bl):return type(c) is tuple and len(c)==n and all(type(v) is int and 0<=v<bl for v in c)
def _codes(c,s,n,bl):return type(c) is tuple and len(c)==s and all(_code(x,n,bl) for x in c)
def _same_float(a,b):return type(a) is float and type(b) is float and struct.pack('>d',a)==struct.pack('>d',b)


def _preflight(d,limits):
    s,n,bl,cap,nb=_geom(d)
    if (type(d.episodes_vsa) is not dict or type(d.episode_slot_codes) is not dict or type(d.role_codes) is not list or type(d.shard_buckets) is not list or type(d.shard_counts) is not list
        or len(d.role_codes)!=s or len(d.shard_buckets)!=s or len(d.shard_counts)!=s):raise ValueError('DHT canonical container geometry')
    count=len(d.episodes_vsa)
    if not count<=min(cap,limits.max_residents) or len(d.episode_slot_codes)!=count:raise ValueError('DHT resident/source budget')
    if any(type(x) is not int or x!=count for x in d.shard_counts):raise ValueError('DHT shard count mismatch')
    # Before allocating index/validation tables, bound all membership lengths
    # and logical symbol visits. The byte estimate is a conservative specified
    # descriptor/payload budget, not process RSS or a hard allocator cap.
    memberships=0;bucket_count=0
    for shard in d.shard_buckets:
        if type(shard) is not dict or len(shard)>min(nb,2*count):raise ValueError('DHT bucket budget')
        bucket_count+=len(shard)
        for bucket,rows in shard.items():
            if type(bucket) is not int or not 0<=bucket<nb or type(rows) is not list or not rows or len(rows)>count:raise ValueError('DHT bucket schema')
            memberships+=len(rows)
            if memberships>2*s*count:raise ValueError('DHT membership budget')
    symbols=(s*(2*count+1)+memberships)*n
    bits=max(1,(bl-1).bit_length());packed_bytes=(n*bits+7)//8
    estimate=4096+count*(512+s*(128+packed_bytes))+memberships*192+bucket_count*256
    if symbols>limits.max_symbols or estimate>limits.max_index_bytes:raise ValueError('DHT preallocation index/scan budget')
    nxt=_limit(d.next_ep_id,0,(1<<63)-1,'allocator');last=d._last_stored_ep_id
    if any(type(e) is not int or not 0<=e<nxt for e in d.episodes_vsa) or any(type(e) is not int or not 0<=e<nxt for e in d.episode_slot_codes):raise ValueError('DHT episode identity inventory')
    if last is not None and (type(last) is not int or last not in d.episodes_vsa):raise ValueError('DHT last stored identity')
    d._validate_next_episode_id()
    return (s,n,bl,cap,nb),count,nxt,last,estimate


def _pack(code,bits):return sum(v<<(i*bits) for i,v in enumerate(code))
def _active(code,bl):
    zero=round(.5*(bl-1));return sum(1<<i for i,v in enumerate(code) if v!=(zero+3*i)%bl)
def _match(a,b,n,bits,mask):
    v=a^b;u=v
    for shift in range(1,bits):u|=v>>shift
    return n-(u&mask).bit_count()


def _buckets(d,code):
    a=d._lsh_bucket(code);b=(code[4]*131+code[5]*37+code[6]*7+code[7])%d.n_lsh_buckets
    return (a,) if a==b else (a,b)


@dataclass(frozen=True,slots=True)
class _View:
    geometry:tuple; roles:tuple; bank_refs:tuple; entries:tuple; buckets:tuple
    next_id:int;last_id:int|None;state_sha256:str;revision:str;estimate:int;epoch:int


def _roots(d):return (d.episodes_vsa,d.episode_slot_codes,d.role_codes,d.shard_buckets,d.shard_counts,*d.shard_buckets)


def _capture(d,scope,incarnation,limits,previous=None,added=(),removed=()):
    geom,count,nxt,last,estimate=_preflight(d,limits);s,n,bl,_,_=geom;roles=tuple(d.role_codes)
    if not _codes(roles,s,n,bl):raise ValueError('DHT noncanonical role codes')
    roots=_roots(d)
    if any(type(e) is not int or not 0<=e<nxt for e in d.episodes_vsa) or any(type(e) is not int for e in d.episode_slot_codes) or d.episodes_vsa.keys()!=d.episode_slot_codes.keys():raise ValueError('DHT episode identity inventory')
    entries=[];expected=set();bits=max(1,(bl-1).bit_length())
    for eid,live in sorted(d.episodes_vsa.items()):
        src=d.episode_slot_codes[eid]
        if type(live) is not tuple or len(live)!=2 or type(live[1]) is not float or not math.isfinite(live[1]) or not _codes(src,s,n,bl) or not _codes(live[0],s,n,bl):raise ValueError('DHT canonical episode/source required')
        for shard,c in enumerate(src):
            if d.bind(c,roles[shard])!=live[0][shard]:raise ValueError('DHT native binding mismatch')
            for b in _buckets(d,c):expected.add((shard,b,eid))
        entries.append((eid,live,src,tuple(_pack(c,bits) for c in src),_active(src[1],bl) if s>1 else 0))
    seen=set();buckets=[]
    for shard_idx,shard in enumerate(d.shard_buckets):
        for b,rows in shard.items():
            for row in rows:
                if type(row) is not tuple or len(row)!=3 or type(row[0]) is not int:raise ValueError('DHT canonical bucket entry')
                eid,c,sal=row;key=(shard_idx,b,eid)
                if key not in expected or key in seen:raise ValueError('DHT wrong/duplicate/stale membership')
                if not _code(c,n,bl) or c!=d.episode_slot_codes[eid][shard_idx] or not _same_float(sal,d.episodes_vsa[eid][1]):raise ValueError('DHT stale membership payload')
                seen.add(key)
            buckets.append((shard_idx,b,rows,tuple(rows)))
    if seen!=expected:raise ValueError('DHT incomplete native membership')
    state=data_sha256((scope,geom,nxt,last,roles,tuple((e,x,c) for e,x,c,_,_ in entries),tuple(sorted(seen))))
    epoch=0 if previous is None else previous.epoch+1
    revision=data_sha256(('lane.dht.exact.revision.v1',scope,incarnation,epoch,None if previous is None else previous.revision,state,added,removed))
    view=_View(geom,roles,roots,tuple(entries),tuple(buckets),nxt,last,state,revision,estimate,epoch)
    if not _fresh(d,view,limits):raise ValueError('DHT owner changed during capture')
    return view


def _fresh(d,view,limits):
    try:
        geom,count,nxt,last,_=_preflight(d,limits)
        if geom!=view.geometry or nxt!=view.next_id or last!=view.last_id or count!=len(view.entries):return False
        if any(a is not b for a,b in zip(_roots(d),view.bank_refs,strict=True)) or any(a is not b for a,b in zip(d.role_codes,view.roles,strict=True)):return False
        if any(type(k) is not int for k in d.episodes_vsa) or any(type(k) is not int for k in d.episode_slot_codes):return False
        for eid,live,src,_,_ in view.entries:
            if d.episodes_vsa.get(eid) is not live or d.episode_slot_codes.get(eid) is not src:return False
        if sum(map(len,d.shard_buckets))!=len(view.buckets):return False
        for shard,b,old,rows in view.buckets:
            now=d.shard_buckets[shard].get(b)
            if now is not old or len(now)!=len(rows) or any(a is not c for a,c in zip(now,rows)):return False
        return True
    except (ValueError,TypeError,KeyError,AttributeError):return False


@dataclass(frozen=True,slots=True)
class QueryReceipt:
    scope:str;revision:str;query_sha256:str;top_k:int;hits:tuple;receipt_sha256:str
    execution_permitted:bool=False


@dataclass(frozen=True,slots=True)
class QueryWindow:
    revision:str;queries:int;unique:int;scored_residents:int;receipts:tuple
    execution_permitted:bool=False


class VersionedExactDHT:
    """One exclusive diagnostic owner; no unguarded public retrieve path."""
    __slots__=('_owner','_scope','_incarnation','_limits','_view')
    def __init__(self,owner,*,scope,limits=WindowLimits(),quiescent=False):
        if quiescent is not True or not _scope(scope) or type(limits) is not WindowLimits:raise ValueError('explicit scoped quiescent DHT owner required')
        self._owner=owner;self._scope=scope;self._incarnation=secrets.token_hex(32);self._limits=limits;self._view=_capture(owner,scope,self._incarnation,limits)
    @property
    def revision(self):
        if self._view is None:raise ValueError('DHT closed window')
        return self._view.revision
    @property
    def resident_ids(self):
        if self._view is None:raise ValueError('DHT closed window')
        return tuple(x[0] for x in self._view.entries)
    @property
    def index_estimate_bytes(self):
        if self._view is None:raise ValueError('DHT closed window')
        return self._view.estimate
    def current(self,owner,expected_revision):return self._view is not None and owner is self._owner and _scope(expected_revision) and expected_revision==self.revision and _fresh(owner,self._view,self._limits)
    def close(self,owner,*,expected_revision):
        """Release all native aliases before compaction or owner replacement.

        Even an already stale window can be discarded. Reopening gets a fresh
        OS nonce (not native RNG), so equal-state old receipts cannot revive.
        """
        if self._view is None or owner is not self._owner or not _scope(expected_revision) or expected_revision!=self.revision:raise ValueError('DHT wrong or closed window')
        self._view=None;self._owner=None
    def refresh(self,owner,*,expected_revision,added,removed):
        old=self._view;lim=self._limits
        if old is None or owner is not self._owner or not _scope(expected_revision) or expected_revision!=old.revision:raise ValueError('DHT wrong owner or stale revision')
        for ids in (added,removed):
            if type(ids) is not tuple or len(ids)>lim.max_residents or any(type(e) is not int or e<0 for e in ids) or tuple(sorted(set(ids)))!=ids:raise ValueError('DHT explicit canonical delta')
        if not (added or removed):raise ValueError('DHT empty delta')
        new=_capture(owner,self._scope,self._incarnation,lim,old,added,removed)
        if new.geometry!=old.geometry or any(a is not b for a,b in zip(new.roles,old.roles,strict=True)) or any(a is not b for a,b in zip(new.bank_refs,old.bank_refs,strict=True)):raise ValueError('DHT geometry/container/role changed')
        a={e:(live,src) for e,live,src,_,_ in old.entries};b={e:(live,src) for e,live,src,_,_ in new.entries}
        if set(added)!=b.keys()-a.keys() or set(removed)!=a.keys()-b.keys() or new.next_id!=old.next_id+len(added) or added!=tuple(range(old.next_id,new.next_id)):raise ValueError('DHT unobserved allocation/membership delta')
        expected_last=added[-1] if added else (None if old.last_id in removed else old.last_id)
        if new.last_id!=expected_last:raise ValueError('DHT unexpected allocator lineage')
        survivors=a.keys()&b.keys()
        if any(a[e][0] is not b[e][0] or a[e][1] is not b[e][1] for e in survivors):raise ValueError('DHT unobserved survivor replacement')
        old_rows={(s,k,x[0]):x for s,k,_,rows in old.buckets for x in rows if x[0] in survivors}
        new_rows={(s,k,x[0]):x for s,k,_,rows in new.buckets for x in rows if x[0] in survivors}
        if old_rows.keys()!=new_rows.keys() or any(old_rows[k] is not new_rows[k] for k in old_rows):raise ValueError('DHT unobserved survivor membership replacement')
        if not _fresh(owner,new,lim):raise ValueError('DHT changed during refresh')
        self._view=new;return new.revision
    def _normalize(self,q):
        s,n,bl,_,_=self._view.geometry
        if type(q) not in (tuple,list) or len(q)!=s or any(type(c) not in (tuple,list) or len(c)!=n or any(type(v) is not int or not 0<=v<bl for v in c) for c in q):raise ValueError('DHT canonical query required')
        return tuple(tuple(c) for c in q)
    def _score(self,q,k):
        s,n,bl,_,_=self._view.geometry;bits=max(1,(bl-1).bit_length());mask=sum(1<<(i*bits) for i in range(n));packed=tuple(_pack(c,bits) for c in q);qa=_active(q[1],bl) if s>1 else 0
        def candidates():
            for eid,live,_,codes,dg in self._view.entries:
                score=0.;hits=0
                for i,(a,b) in enumerate(zip(packed,codes,strict=True)):
                    if i==1:
                        union=(qa|dg).bit_count();sim=(qa&dg).bit_count()/union if union else 0.
                    else:sim=_match(a,b,n,bits,mask)/n
                    if sim>=.25:score+=sim*(1.+.05*live[1]);hits+=1
                if hits:yield (eid,score,hits)
        return tuple(heapq.nsmallest(k,candidates(),key=lambda z:(-z[1],z[0])))
    def query_window(self,owner,queries,*,expected_revision,top_k=5,deduplicate=False):
        if not self.current(owner,expected_revision):raise ValueError('DHT stale/wrong read revision')
        lim=self._limits;k=_limit(top_k,1,min(1024,lim.max_hits),'top k')
        if type(deduplicate) is not bool or type(queries) not in (tuple,list) or not 1<=len(queries)<=lim.max_queries or len(queries)*min(k,len(self._view.entries))>lim.max_hits or len(queries)*self._view.geometry[0]*self._view.geometry[1]>lim.max_symbols:raise ValueError('DHT query/result preallocation budget')
        qs=tuple(self._normalize(q) for q in queries);cache={};out=[];work=0
        for q in qs:
            if deduplicate and q in cache:hits=cache[q]
            else:
                hits=self._score(q,k);work+=len(self._view.entries)
                if deduplicate:cache[q]=hits
            dig=data_sha256(q);rc=data_sha256((self._scope,expected_revision,dig,k,hits))
            out.append(QueryReceipt(self._scope,expected_revision,dig,k,hits,rc))
        if not self.current(owner,expected_revision):raise ValueError('DHT changed during read')
        return QueryWindow(expected_revision,len(qs),len(set(qs)),work,tuple(out))
    def query(self,owner,query,*,expected_revision,top_k=5):return self.query_window(owner,(query,),expected_revision=expected_revision,top_k=top_k).receipts[0]
    def validate_receipt(self,owner,query,receipt):
        if type(receipt) is not QueryReceipt or receipt.execution_permitted is not False or receipt.scope!=self._scope or not self.current(owner,receipt.revision):raise ValueError('DHT stale or foreign query receipt')
        if self.query(owner,query,expected_revision=receipt.revision,top_k=receipt.top_k)!=receipt:raise ValueError('DHT invalid query receipt')
        return True
