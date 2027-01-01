"""Bulk source+M transaction, same commitments as incremental path.

Optimizes hashes only inside a single trusted construction: old raw
commitment verified once; unchanged receipt pins reused; new immutable
source leaves validated and identity-bound before applying M. No API accepts
an externally supplied 'validated' leaf or skips source validation.
"""
from collections import defaultdict
from types import MappingProxyType
from ..purple_delta_source_20270101.persistent import get,put_many
from ..purple_delta_source_20270101.source import Source,Shard,GroupBucket,EvidenceReceipt,witness_seal
from ..purple_delta_source_20270101.memory import Pair,Memory
from ..purple_tiered_memory_20270101.tiered import Tile,digest,value_signature
from ..purple_tt_consolidation_20270101.carrier import field_valid

def _validate_event(event,source,seen):
    if len(event)==4:key,group,revision,value=event;origin=""
    elif len(event)==5:key,group,revision,value,origin=event
    else:raise ValueError("receipt arity")
    if type(key) is not tuple or len(key)<2 or any(type(i) is not int or i<0 for i in key):
        raise ValueError("key")
    if key[0]>=1<<source.depth or not isinstance(group,str) or not group or len(group)>128:
        raise ValueError("tile/source")
    if not isinstance(origin,str) or len(origin)>128:raise ValueError("origin")
    if type(revision) is not int or revision<0 or (key,group) in seen:raise ValueError("revision")
    if value is not None and not field_valid(value):raise ValueError("field")
    seen.add((key,group))
    return key,group,revision,value,origin

def _source_bulk(source,changes,expected_head,group=None):
    if expected_head!=source.head or not source.valid_header():raise ValueError("stale transaction")
    metrics=dict(source_receipt_hashes=0,source_keys_resolved=0,source_tree_nodes_created=0,
                 reverse_tree_nodes_created=0,reverse_group_changes=0,reverse_revoke_row_scans=0)
    batches=defaultdict(list);seen=set()
    if group is not None:
        if changes is not None:raise ValueError("mixed transaction")
        for t in source.group_tiles(group):
            old=source.tile(t)
            metrics["reverse_revoke_row_scans"]+=len(old.rows)
            for r in old.rows:
                if r.group==group and r.value is not None:
                    batches[t].append(_validate_event((r.key,group,r.revision+1,None),source,seen))
    else:
        for event in changes:
            parsed=_validate_event(event,source,seen);batches[parsed[0][0]].append(parsed)
    fresh={};reverse_deltas={}
    for i,events in sorted(batches.items()):
        old=source.tile(i)
        rows={};pins={}
        if old is not None:
            # Hash exact prior payload only once. The old commitment checks
            # those hashes; pin reuse is confined to the same frozen receipts.
            oldpins=tuple(r.pin for r in old.rows)
            metrics["source_receipt_hashes"]+=len(oldpins)
            if (not old.view_valid() or
                old.raw_commitment!=digest((oldpins,tuple(sorted(old.index.items()))))):
                raise ValueError("corrupt source shard")
            rows={(r.key,r.group):r for r in old.rows}
            pins={(r.key,r.group):p for r,p in zip(old.rows,oldpins,strict=True)}
        touched=set()
        for key,g,rev,value,origin in events:
            prior=rows.get((key,g))
            if rev!=(prior.revision+1 if prior else 0):raise ValueError("revision")
            receipt=EvidenceReceipt(source.namespace,key,g,rev,None if value is None else tuple(map(float,value)),origin)
            rows[key,g]=receipt;pins[key,g]=receipt.pin
            metrics["source_receipt_hashes"]+=1
            touched.add(key)
        # One sorted source/metadata pass; content never copied into witness.
        by=defaultdict(list); active=set();ordered=[]
        keys=sorted(rows)
        for j,k in enumerate(keys):
            r=rows[k];ordered.append(r);by[r.key].append(j)
            if r.value is not None:active.add(r.group)
        if len(by)>source.shard_cap or max(map(len,by.values()),default=0)>source.group_cap:
            raise ValueError("source capacity")
        index={k:tuple(v) for k,v in by.items()}
        view=dict(old.pin_view) if old else {}
        for k in touched:
            live=[ordered[j] for j in index[k] if ordered[j].value is not None]
            if not live:view[k]=("revoked",None,None)
            elif len(live)<2 or any(r.value!=live[0].value for r in live):view[k]=("uncertain",None,None)
            else:
                p=digest(tuple(pins[r.key,r.group] for r in live))
                view[k]=("observed",p,value_signature(p,live[0].value))
        metrics["source_keys_resolved"]+=len(touched)
        active=frozenset(active)
        raw=digest((tuple(pins[k] for k in keys),tuple(sorted(index.items()))))
        witness=witness_seal(view,active)
        new=Shard(tuple(ordered),MappingProxyType(index),MappingProxyType(view),active,raw,witness,digest((raw,witness)))
        fresh[i]=new
        for g in (old.active_groups if old else frozenset())^active:
            if g not in reverse_deltas:reverse_deltas[g]=set(source.group_tiles(g))
            if g in active:reverse_deltas[g].add(i)
            else:reverse_deltas[g].discard(i)
    root,n=put_many(source.root,source.depth,{i:(s,s.seal) for i,s in fresh.items()})
    metrics["source_tree_nodes_created"]=n
    buckets={}
    for g,ids in sorted(reverse_deltas.items()):
        j=source.group_index(g)
        if j not in buckets:
            b=get(source.reverse,j,8);buckets[j]=dict(b.items) if b else {}
        if ids:buckets[j][g]=tuple(sorted(ids))
        else:buckets[j].pop(g,None)
        metrics["reverse_group_changes"]+=1
    reverse_updates={}
    for j,values in buckets.items():
        b=GroupBucket(tuple(sorted(values.items()))) if values else None
        reverse_updates[j]=(b,b.seal if b else "")
    reverse,n=put_many(source.reverse,8,reverse_updates)
    metrics["reverse_tree_nodes_created"]=n
    new=Source._snapshot(source.namespace,source.epoch+1,source.head,source.depth,source.shard_cap,
                         source.group_cap,root,reverse,tuple(sorted(fresh)))
    return new,fresh,metrics

def _memory_bulk(mem,prior,new,fresh):
    # This function is called only with freshly constructed immutable
    # source leaves. A caller cannot provide a prevalidated 'fresh' map.
    if not mem.valid_header() or prior.head!=mem.source_head or prior.epoch!=mem.epoch:
        raise ValueError("old M/source mismatch")
    touched,visits=new.transition(prior)
    if touched!=tuple(sorted(fresh)):raise ValueError("incomplete delta")
    updates={}
    metrics=dict(memory_tiles_visited=0,memory_records_materialized=0,memory_tree_nodes_created=0,compacted=0,
                 source_receipt_hashes_for_m=0,delta_proof_nodes_visited=visits)
    for i in touched:
        shard=new.tile(i)
        if shard is not fresh[i] or not shard.view_valid():raise ValueError("new source mismatch")
        old=mem.tile(i)
        if old is not None and not old.valid():raise ValueError("corrupt M")
        vals=shard.current_records()
        metrics["memory_tiles_visited"]+=1;metrics["memory_records_materialized"]+=len(vals)
        if any(len(k)!=len(mem.shape)-1 or any(v>=n for v,n in zip(k,mem.shape[:-1],strict=True)) for k in vals):
            raise ValueError("shape")
        prior_keys=set(old.live()) if old else set()
        keep=sorted(prior_keys&vals.keys())+sorted(vals.keys()-prior_keys)
        target={k:vals[k] for k in keep[:mem.record_cap]}
        if not target:next_tile=None
        elif old:
            next_tile,compact=old.apply(target,mem.overlay_cap,mem.record_cap*32,mem.strategy,120)
            metrics["compacted"]+=int(compact)
        else:next_tile=Tile.make(mem.shape,target,mem.record_cap*32,strategy=mem.strategy)
        if next_tile is not old:updates[i]=(next_tile,next_tile.seal if next_tile else "")
    root,n=put_many(mem.root,mem.depth,updates);metrics["memory_tree_nodes_created"]=n
    return Memory._snapshot(mem.namespace,new.head,new.epoch,mem.depth,mem.shape,mem.record_cap,
                            mem.overlay_cap,mem.strategy,root),metrics

def transact(pair,changes,expected_head,*,group=None):
    new,fresh,smetrics=_source_bulk(pair.source,changes,expected_head,group)
    mem,mmetrics=_memory_bulk(pair.memory,pair.source,new,fresh)
    return Pair(new,mem),dict(smetrics,mmetrics=mmetrics)
