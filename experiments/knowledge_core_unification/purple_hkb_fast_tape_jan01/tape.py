"""Source-complete, feature-selective fast chain sample tape.

Only actual qualified event row/Pin references and derived scalar training
samples; no duplicated raw fact fields, no target/held observations imported.
Private mutable routing tables protected by the owning TapeGate transaction;
feature roots path-copy immutable dual semantic/provenance Merkle nodes.
"""
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from collections import defaultdict
import numpy as np
from ..hkb.body import _id,_receipt
from ..hkb.contract import encode,require
from ..purple_hkb_deep_law_jan01.histories import FEATURES,SCHEMA,qualify,coordinates,addr,alpha_of,same
from ..purple_hkb_deep_law_jan01.models import SHAPE
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap
from ..purple_hkb_compact_issuance_jan01.incidence import compact_inventory
ZERO=bytes(32);DEPTH=11
DELETE=object()
def H(b):return sha256(b).digest()
def flat(cell):
    n=0
    for v,d in zip(cell,SHAPE,strict=True):n=n*d+v
    return n

@dataclass(frozen=True,slots=True)
class Stamp:
    event:str
    row:object
    pins:tuple
    groups:tuple
    def prefix(self):
        r=self.row
        return (r.scope,r.context,r.time,r.right,r.partition) if r.predicate.startswith("prep-") else None
    def need(self):
        r=self.row;return r.scope,r.context,r.time-1,r.left,r.partition
    def target(self):return self.row.predicate.startswith("act-")

def stamp_event(owner,event):
    try:q=qualify(owner,event)
    except ValueError:return None
    if q is None or q.row.predicate not in SCHEMA:return None
    pins=tuple(owner._active[receipt[0]][0]for receipt in q.pins)
    require(tuple(sorted(_receipt(p)for p in pins))==q.pins,"exact qualified event pins")
    return Stamp(event,q.row,pins,q.groups)

@dataclass(frozen=True,slots=True)
class Chain:
    target:str
    events:tuple
    cell:tuple
    part:str
    alphas:tuple
    groups:tuple
    receipt_proof:bytes

def raw_field(r,side):
    return {i:(lev,dict(r.before if side=="before" else r.after)[i]) for i,lev in (r.before_levels if side=="before" else r.after_levels)}
def chain_for(events,prefixes,target,roles):
    t=events.get(target)
    if t is None or not t.target():return None
    seconds=prefixes.get(t.need(),())
    if len(seconds)!=1:return None
    second=events.get(next(iter(seconds)))
    if second is None:return None
    firsts=prefixes.get(second.need(),())
    if len(firsts)!=1:return None
    first=events.get(next(iter(firsts)))
    if first is None:return None
    a,b,c=first.row,second.row,t.row
    if not same(raw_field(a,"after"),raw_field(b,"before"))or not same(raw_field(b,"after"),raw_field(c,"before")):return None
    cell=coordinates(a,b,addr((c.scope,c.context,c.time),c.predicate,c.left),roles)
    before=raw_field(c,"before");after=raw_field(c,"after");alphas=[]
    for f in FEATURES:
        if f not in before or f not in after or before[f][0]!=after[f][0]:alphas.append(None)
        else:alphas.append(alpha_of(before[f][1],after[f][1]))
    pins=sorted(_receipt(p)for stamp in (first,second,t)for p in stamp.pins)
    return Chain(target,(first.event,second.event,t.event),cell,c.partition,tuple(alphas),
                 tuple(sorted(set(first.groups+second.groups+t.groups))),H(encode(pins)))

@dataclass(frozen=True,slots=True)
class Node:
    sem:bytes
    prov:bytes
    count:int
    left:object=None
    right:object=None
    chain:object=None
def sem(n):return ZERO if n is None else n.sem
def prov(n):return ZERO if n is None else n.prov
def count(n):return 0 if n is None else n.count
def leaf(chain,fi):
    a=chain.alphas[fi];require(a is not None,"qualified feature")
    s=H(encode([FEATURES[fi],chain.cell,chain.part,a.hex()]))
    return Node(s,H(b"p"+s+chain.receipt_proof),1,chain=chain)
def apply(root,updates,fi):
    require(all(type(k)is int and 0<=k<2**DEPTH for k in updates),"feature tree address")
    def visit(node,d,items):
        if not items:return node,0
        if d==0:
            chain=items[0][1]
            new=None if chain is None else leaf(chain,fi)
            if sem(new)==sem(node) and prov(new)==prov(node):return node,0
            return new,1
        bit=1<<(d-1);left=[];right=[]
        for k,v in items:(right if k&bit else left).append((k,v))
        l,lc=visit(node.left if node else None,d-1,left);r,rc=visit(node.right if node else None,d-1,right)
        if node is not None and l is node.left and r is node.right:return node,lc+rc
        if l is None and r is None:return None,lc+rc+1
        return Node(H(b"S"+sem(l)+sem(r)),H(b"P"+prov(l)+prov(r)),count(l)+count(r),l,r),lc+rc+1
    return visit(root,DEPTH,tuple(sorted(updates.items())))
def leaves(n):
    if n is None:return
    if n.chain is not None:yield n.chain;return
    yield from leaves(n.left);yield from leaves(n.right)

class Overlay:
    def __init__(self,base):self.base=base;self.changes={}
    def get(self,k,default=None):
        value=self.changes.get(k,DELETE)
        if k in self.changes:return default if value is DELETE else value
        return self.base.get(k,default)
    def set(self,k,v):self.changes[k]=v
    def drop(self,k):self.changes[k]=DELETE
    def members(self,k,event,delta):
        if k is None:return
        old=self.get(k,frozenset())
        require((event not in old)if delta==1 else(event in old),"dependency incidence mismatch")
        new=old|{event}if delta==1 else old-{event}
        if new:self.set(k,frozenset(new))
        else:self.drop(k)
    def partition(self,k,part,delta):
        old=self.get(k,(0,0));i=0 if part=="fit" else 1
        require(part in ("fit","validate"),"typed partition")
        new=list(old);new[i]+=delta;require(new[i]>=0,"partition incidence underflow")
        if any(new):self.set(k,tuple(new))
        else:self.drop(k)
    def publish(self,undo):
        for k,v in self.changes.items():
            undo.append((self.base,k,k in self.base,self.base.get(k)))
            if v is DELETE:self.base.pop(k,None)
            else:self.base[k]=v

def undo_maps(undo):
    for base,k,present,prior in reversed(undo):
        if present:base[k]=prior
        else:base.pop(k,None)
def change_stamp(s,delta,prefixes,needs,entities,groups):
    prefixes.members(s.prefix(),s.event,delta);needs.members(s.need(),s.event,delta)
    for k in (s.row.left,s.row.right):entities.partition(k,s.row.partition,delta)
    for k in s.groups:groups.partition(k,s.row.partition,delta)
def check_partition(*overlays):
    for o in overlays:
        for v in o.changes.values():
            if v is not DELETE:require(not(v[0] and v[1]),"fit/cal entity or group overlap")
def closure(events,needs,changed):
    targets=set()
    for eid in changed:
        s=events.get(eid)
        if s is None:continue
        if s.target():targets.add(eid);continue
        for cid in needs.get(s.prefix(),()):
            c=events.get(cid)
            if c is None:continue
            if c.target():targets.add(cid);continue
            for tid in needs.get(c.prefix(),()):
                t=events.get(tid)
                if t is not None and t.target():targets.add(tid)
    return targets

class Tape:
    def __init__(self,owner,guard=None):
        require(type(owner._atlas)is PersistentAtlas,"actual immutable Atlas tape owner")
        require(bootstrap(owner).seal==owner._atlas._state.seal,"incomplete source bootstrap")
        self.owner=owner;self.guard=guard
        self._events={};self._prefixes={};self._needs={};self._entities={};self._groups={};self._chains={};self._cells={}
        p,n,e,g=(Overlay(x) for x in (self._prefixes,self._needs,self._entities,self._groups))
        for eid in sorted({_id(r.scope,r.event)for _,r in owner._active.values()}):
            stamp=stamp_event(owner,eid)
            if stamp is None:continue
            self._events[eid]=stamp;change_stamp(stamp,1,p,n,e,g)
        check_partition(e,g)
        for overlay in (p,n,e,g):overlay.publish([])
        updates=[{}for _ in FEATURES]
        for eid in self._events:
            c=chain_for(self._events,self._prefixes,eid,owner.roles)
            if c is None:continue
            require(c.cell not in self._cells,"duplicate context cell across fit/cal histories")
            self._chains[eid]=c;self._cells[c.cell]=eid
            for i,a in enumerate(c.alphas):
                if a is not None:updates[i][flat(c.cell)]=c
        self.roots=tuple(apply(None,u,i)[0]for i,u in enumerate(updates));self.versions=tuple(0 for _ in FEATURES)
        self.token=object();self.state=owner._atlas._state;self.delta=owner._atlas._last_delta
    @property
    def chains(self):return MappingProxyType(self._chains)
    @property
    def events(self):return MappingProxyType(self._events)
    def current(self):
        a=self.owner._atlas
        return (type(a)is PersistentAtlas and a._state is self.state and a._last_delta is self.delta
                and (self.guard is None or self.guard.current()))
    def roots_for(self,feature):
        i=FEATURES.index(feature);return sem(self.roots[i]),prov(self.roots[i]),self.versions[i]
    def arrays(self,feature):
        require(self.current(),"stale source tape")
        i=FEATURES.index(feature);rows={"fit":[],"validate":[]};groups=set()
        for c in leaves(self.roots[i]):
            rows[c.part].append((c.cell,c.alphas[i]));groups.update(c.groups)
        result={part:(np.array([x for x,y in vals],dtype=int).reshape(-1,len(SHAPE)),np.array([y for x,y in vals]))for part,vals in rows.items()}
        return result,tuple(sorted(groups))
    def global_proof(self):
        pins=[]
        for c in self._chains.values():
            for e in c.events:pins.extend(_receipt(p)for p in self._events[e].pins)
        return H(encode([self.owner._owner.namespace,sorted(pins)])).hex()
    def exact(self,other):
        return (self._events.keys()==other._events.keys()and self._chains==other._chains and self._cells==other._cells
                and self._prefixes==other._prefixes and self._needs==other._needs and self._entities==other._entities and self._groups==other._groups
                and all((sem(a),prov(a),count(a))==(sem(b),prov(b),count(b))for a,b in zip(self.roots,other.roots))
                and all(self._events[k].row is other._events[k].row and all(x is y for x,y in zip(self._events[k].pins,other._events[k].pins,strict=True))for k in self._events))

class Stage:
    def __init__(self,tape,changed):
        self.tape=tape;self.old_roots=tape.roots;self.old_versions=tape.versions
        self.events,self.prefixes,self.needs,self.entities,self.groups,self.chains,self.cells=(
            Overlay(x)for x in (tape._events,tape._prefixes,tape._needs,tape._entities,tape._groups,tape._chains,tape._cells))
        oldtargets=closure(tape._events,tape._needs,changed)
        for eid in sorted(changed):
            old=tape._events.get(eid);new=stamp_event(tape.owner,eid)
            if old is not None:change_stamp(old,-1,self.prefixes,self.needs,self.entities,self.groups)
            if new is not None:
                change_stamp(new,1,self.prefixes,self.needs,self.entities,self.groups);self.events.set(eid,new)
            else:self.events.drop(eid)
        check_partition(self.entities,self.groups)
        targets=oldtargets|closure(self.events,self.needs,changed)
        updates=[{}for _ in FEATURES]
        for eid in sorted(targets):
            old=tape._chains.get(eid)
            if old is not None:
                self.cells.drop(old.cell);self.chains.drop(eid)
                for i,a in enumerate(old.alphas):
                    if a is not None:updates[i][flat(old.cell)]=None
        for eid in sorted(targets):
            new=chain_for(self.events,self.prefixes,eid,tape.owner.roles)
            if new is None:continue
            require(self.cells.get(new.cell)is None,"duplicate context cell across fit/cal histories")
            self.cells.set(new.cell,eid);self.chains.set(eid,new)
            for i,a in enumerate(new.alphas):
                if a is not None:updates[i][flat(new.cell)]=new
        roots=[];versions=[];nodes=0;sem_changed=[];prov_changed=[]
        for i,u in enumerate(updates):
            old=tape.roots[i];root,c=apply(old,u,i);nodes+=c;roots.append(root)
            if sem(root)!=sem(old):sem_changed.append(FEATURES[i])
            if prov(root)!=prov(old):prov_changed.append(FEATURES[i])
            versions.append(tape.versions[i]+int(sem(root)!=sem(old)or prov(root)!=prov(old)))
        self.roots=tuple(roots);self.versions=tuple(versions)
        self.metrics=dict(tape_changed_events=len(changed),tape_affected_targets=len(targets),tape_nodes=nodes,
                          semantic_features_changed=sem_changed,provenance_features_changed=prov_changed)
    def publish(self):
        undo=[]
        try:
            for overlay in (self.events,self.prefixes,self.needs,self.entities,self.groups,self.chains,self.cells):overlay.publish(undo)
            self.tape.roots=self.roots;self.tape.versions=self.versions
        except Exception:
            self.rollback(undo);raise
        return undo
    def rollback(self,undo):
        undo_maps(undo);self.tape.roots=self.old_roots;self.tape.versions=self.old_versions
