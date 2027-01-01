"""Versioned source authority by tile plus sparse reverse source index.

Exact source values live ONLY in receipts. Pin/fingerprint cache is bounded
per shard. Source identity is trusted; no real-world authentication claim.
"""
from dataclasses import dataclass
from types import MappingProxyType
from collections import defaultdict
from hashlib import sha256
from .persistent import get,put_many,seal,changed,leaves,nodes
from ..purple_tiered_memory_20270101.tiered import Receipt,digest,value_signature
from ..purple_tt_consolidation_20270101.carrier import field_valid

@dataclass(frozen=True)
class EvidenceReceipt(Receipt):
    origin:str=""
    @property
    def pin(self):
        # Preserve source pins of the detached baseline in synthetic controls.
        return digest((super().pin,self.origin)) if self.origin else super().pin

def resolve_group(rows):
    live=[r for r in rows if r.value is not None]
    if not live:return "revoked",None,None
    if len(live)<2 or any(r.value!=live[0].value for r in live):return "uncertain",None,None
    p=digest(tuple(r.pin for r in live))
    return "observed",p,value_signature(p,live[0].value)

# Two-domain seal: raw receipts/index remain committed, while a read need
# only verify the pin/fingerprint view, which contains no exact payload.
def raw_seal(rows,index):
    return digest((tuple(r.pin for r in rows),tuple(sorted(index.items()))))

def witness_seal(view,active):
    return digest((tuple(sorted((k,s,p,f.hex() if f else None) for k,(s,p,f) in view.items())),
                   tuple(sorted(active))))

@dataclass(frozen=True)
class Shard:
    rows:tuple
    index:object
    pin_view:object
    active_groups:frozenset
    raw_commitment:str
    witness_commitment:str
    seal:str
    @classmethod
    def make(cls,rows,*,prior=None,touched=()):
        rows=tuple(sorted(rows,key=lambda r:(r.key,r.group)))
        by=defaultdict(list)
        for i,r in enumerate(rows):by[r.key].append(i)
        ix={k:tuple(v) for k,v in by.items()}
        if prior is None:
            view={k:resolve_group([rows[i] for i in indices]) for k,indices in ix.items()}
        else:
            view=dict(prior.pin_view)
            for k in touched:
                view[k]=resolve_group([rows[i] for i in ix[k]])
        active=frozenset(r.group for r in rows if r.value is not None)
        raw=raw_seal(rows,ix);witness=witness_seal(view,active)
        return cls(rows,MappingProxyType(ix),MappingProxyType(view),active,raw,witness,digest((raw,witness)))
    def view_valid(self):
        return (self.witness_commitment==witness_seal(self.pin_view,self.active_groups)
                and self.seal==digest((self.raw_commitment,self.witness_commitment)))
    def valid(self):
        return self.view_valid() and self.raw_commitment==raw_seal(self.rows,self.index)
    def current_records(self):
        # The numeric payload is taken only from current primary receipts;
        # view has no exact coefficient duplicate.
        out={}
        for key,(status,p,signature) in self.pin_view.items():
            if status=="observed":
                r=next(self.rows[i] for i in self.index[key] if self.rows[i].value is not None)
                out[key[1:]]=p,r.value
        return out

@dataclass(frozen=True)
class GroupBucket:
    items:tuple
    @property
    def seal(self):return digest(self.items)

@dataclass(frozen=True)
class Source:
    namespace:str
    epoch:int
    parent:str
    depth:int
    shard_cap:int
    group_cap:int
    root:object
    reverse:object
    touched:tuple
    head:str
    @classmethod
    def create(cls,namespace,depth=7,shard_cap=64,group_cap=8):
        if not (1<=depth<=12 and 1<=shard_cap<=4096 and 2<=group_cap<=32):
            raise ValueError("limits")
        return cls._snapshot(namespace,0,"",depth,shard_cap,group_cap,None,None,())
    @classmethod
    def _snapshot(cls,namespace,epoch,parent,depth,shard_cap,group_cap,root,reverse,touched):
        head=digest((namespace,epoch,parent,depth,shard_cap,group_cap,seal(root),seal(reverse),touched))
        return cls(namespace,epoch,parent,depth,shard_cap,group_cap,root,reverse,touched,head)
    def valid_header(self):
        return self.head==digest((self.namespace,self.epoch,self.parent,self.depth,self.shard_cap,
                                  self.group_cap,seal(self.root),seal(self.reverse),self.touched))
    def tile(self,tile_id):
        return get(self.root,tile_id,self.depth)
    def proof(self,key):
        t=self.tile(key[0])
        if t and not t.view_valid():return "interference",None,None
        return t.pin_view.get(key,("unknown",None,None)) if t else ("unknown",None,None)
    @staticmethod
    def group_index(group):return sha256(group.encode()).digest()[0]
    def group_tiles(self,group):
        b=get(self.reverse,self.group_index(group),8)
        return tuple(dict(b.items).get(group,())) if b else ()
    def observe(self,changes,expected_head):
        if not self.valid_header() or expected_head!=self.head:raise ValueError("stale transaction")
        batches=defaultdict(list); seen=set()
        for event in changes:
            if len(event)==4:key,group,revision,value=event;origin=""
            elif len(event)==5:key,group,revision,value,origin=event
            else:raise ValueError("receipt arity")
            if not isinstance(origin,str) or len(origin)>128:raise ValueError("origin")
            if type(key) is not tuple or len(key)<2 or any(type(i) is not int or i<0 for i in key):
                raise ValueError("key")
            if key[0]>=1<<self.depth or not isinstance(group,str) or not group or len(group)>128:
                raise ValueError("tile/source")
            if type(revision) is not int or revision<0 or (key,group) in seen:
                raise ValueError("duplicate or invalid revision")
            if value is not None and not field_valid(value):raise ValueError("field")
            seen.add((key,group));batches[key[0]].append((key,group,revision,value,origin))
        # Immutable construction: no published root until all validation passes.
        root=self.root; reverse=self.reverse; metrics=dict(shard_receipt_scans=0,source_keys_resolved=0,
                                                source_tree_nodes_created=0,reverse_tree_nodes_created=0,reverse_group_changes=0,
                                                source_receipt_hashes=0)
        reverse_deltas={};root_updates={}
        for tile_id,events in sorted(batches.items()):
            old=self.tile(tile_id)
            if old and not old.valid():raise ValueError("corrupt source shard")
            rows={(r.key,r.group):r for r in old.rows} if old else {}
            metrics["shard_receipt_scans"]+=len(rows)
            metrics["source_receipt_hashes"]+=len(rows) # old shard verification
            touched=set()
            for key,group,revision,value,origin in events:
                prev=rows.get((key,group))
                if revision!=(prev.revision+1 if prev else 0):raise ValueError("revision")
                rows[key,group]=EvidenceReceipt(self.namespace,key,group,revision,None if value is None else tuple(map(float,value)),origin)
                touched.add(key)
            counts=defaultdict(int)
            for key,group in rows:counts[key]+=1
            if len(counts)>self.shard_cap or max(counts.values(),default=0)>self.group_cap:raise ValueError("source capacity")
            shard=Shard.make(rows.values(),prior=old,touched=touched)
            # Charge full local descriptor sort/seal, count exact source rows separately.
            metrics["shard_receipt_scans"]+=len(rows)
            metrics["source_keys_resolved"]+=len(touched)
            metrics["source_receipt_hashes"]+=len(rows)+sum(
                sum(shard.rows[i].value is not None for i in shard.index[k])
                for k in touched if shard.pin_view[k][0]=="observed")
            root_updates[tile_id]=(shard,shard.seal)
            oldgroups=old.active_groups if old else frozenset()
            for group in oldgroups^shard.active_groups:
                if group not in reverse_deltas:reverse_deltas[group]=set(self.group_tiles(group))
                if group in shard.active_groups:reverse_deltas[group].add(tile_id)
                else:reverse_deltas[group].discard(tile_id)
        root,metrics["source_tree_nodes_created"]=put_many(root,self.depth,root_updates)
        # Reverse source membership contains only live tile IDs, not payloads.
        bucket_updates={}
        for group,ids in sorted(reverse_deltas.items()):
            index=self.group_index(group)
            if index not in bucket_updates:
                old_bucket=get(reverse,index,8)
                bucket_updates[index]=dict(old_bucket.items) if old_bucket else {}
            values=bucket_updates[index]
            if ids:values[group]=tuple(sorted(ids))
            else:values.pop(group,None)
            metrics["reverse_group_changes"]+=1
        reverse_updates={}
        for index,values in bucket_updates.items():
            bucket=GroupBucket(tuple(sorted(values.items()))) if values else None
            reverse_updates[index]=(bucket,bucket.seal if bucket else "")
        reverse,metrics["reverse_tree_nodes_created"]=put_many(reverse,8,reverse_updates)
        return self._snapshot(self.namespace,self.epoch+1,self.head,self.depth,self.shard_cap,self.group_cap,
                              root,reverse,tuple(sorted(batches))),metrics
    def revoke_group(self,group,expected_head):
        # No global scan. The finite reverse tree returns affected tiles.
        changes=[]; scanned=0
        for t in self.group_tiles(group):
            shard=self.tile(t);scanned+=len(shard.rows)
            changes.extend((r.key,group,r.revision+1,None) for r in shard.rows
                           if r.group==group and r.value is not None)
        result,counts=self.observe(changes,expected_head)
        counts["reverse_revoke_row_scans"]=scanned
        return result,counts
    def transition(self,prior):
        if (self.namespace!=prior.namespace or self.epoch!=prior.epoch+1 or self.parent!=prior.head
            or not self.valid_header() or not prior.valid_header()
            or (self.depth,self.shard_cap,self.group_cap)!=(prior.depth,prior.shard_cap,prior.group_cap)):
            raise ValueError("stale/foreign transition")
        actual,visits=changed(prior.root,self.root,self.depth)
        if actual!=self.touched:raise ValueError("incomplete delta")
        return actual,visits
    def stats(self):
        shards=list(leaves(self.root,self.depth))
        groups=[(g,ids) for _,bucket in leaves(self.reverse,8) for g,ids in bucket.items]
        return dict(shards=len(shards),receipts=sum(len(s.rows) for _,s in shards),
                    witness_entries=sum(len(s.pin_view) for _,s in shards),
                    witness_fingerprint_bytes=sum(16 for _,s in shards for status,p,f in s.pin_view.values() if f),
                    reverse_tile_memberships=sum(len(ids) for g,ids in groups),
                    source_nodes=nodes(self.root),reverse_nodes=nodes(self.reverse))
