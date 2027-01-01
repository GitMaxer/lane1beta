"""Detached feature-local cell occupancy over a single actual source/M.
No alternate fact authority: per-feature unique training chains only; all
same-feature duplicate cells are quarantined with separate source proofs,
including identical-valued and cross-partition cases. Disjoint-feature
chains may share the same categorical coordinate without poisoning others.
"""
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType,SimpleNamespace
from collections import defaultdict
import numpy as np
from ..hkb.body import _id
from ..hkb.contract import encode,require,Observation
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_fast_tape_jan01.tape import stamp_event,chain_for,Overlay,change_stamp,check_partition,flat,apply,leaves,sem,prov,count
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_hkb_same_owner_tape_jan01.observer import derive
from ..purple_hkb_compact_issuance_jan01.accounting import heap

def H(v):return sha256(encode(v)).hexdigest()

def row_proof(c,fi):return (c.target,c.events,c.part,c.cell,c.alphas[fi].hex(),c.receipt_proof.hex(),c.groups)
@dataclass(frozen=True,slots=True)
class ConsensusSample:
    """One exact operator-training coordinate, never one factual event."""
    target:str
    events:tuple
    cell:tuple
    part:str
    alphas:tuple
    groups:tuple
    receipt_proof:bytes

def classify(cs,fi,events,mode):
    require(mode in ('strict','exact_consensus'),'explicit collision policy')
    if len(cs)<=1:return (cs[0]if cs else None),None
    parts={c.part for c in cs};values={c.alphas[fi].hex()for c in cs};status='cross_partition_duplicate'if len(parts)>1 else 'duplicate_agree'if len(values)==1 else 'duplicate_conflict'
    records=tuple(row_proof(c,fi)for c in cs);sample=None
    if status=='duplicate_agree'and mode=='exact_consensus':
        groups=set();entities=set();independent=True
        for c in cs:
            ce=set();cg=set(c.groups)
            for k in c.events:s=events[k];ce.update((s.row.left,s.row.right))
            if cg&groups or ce&entities:independent=False
            groups.update(cg);entities.update(ce)
        if independent:
            status='duplicate_agree_consensus';proof=sha256(encode(['exact-agreement-operator-sample',FEATURES[fi],records])).digest();alphas=tuple(cs[0].alphas[fi]if i==fi else None for i in range(len(FEATURES)))
            sample=ConsensusSample('consensus:'+proof.hex(),tuple(sorted({e for c in cs for e in c.events})),cs[0].cell,cs[0].part,alphas,tuple(sorted(groups)),proof)
    return sample,(status,records)

@dataclass(frozen=True,slots=True)
class FeatureStamp:
    semantic:bytes
    provenance:bytes
    collision_sha:str
    count:int

class View:
    def __init__(self,body,*,mode='strict'):
        require(mode in ('strict','exact_consensus'),'explicit immutable collision mode')
        require(type(body)is PersistentCompactGate and body.guard.current(),'actual persistent sole source');o=body.owner;require(type(o._atlas)is PersistentAtlas and bootstrap(o).seal==o._atlas._state.seal,'complete actual current source')
        state=o._atlas._state;cut=body._state();n=len(o._journal);events={};prefixes={};needs={};entities={};groups={};p,d,e,g=(Overlay(x)for x in(prefixes,needs,entities,groups))
        for eid in sorted({_id(r.scope,r.event)for _,r in o._active.values()}):
            s=stamp_event(o,eid)
            if s is None:continue
            events[eid]=s;change_stamp(s,1,p,d,e,g)
        # Do not relax the existing entity/group fit-cal partition firewall.
        check_partition(e,g)
        for x in(p,d,e,g):x.publish([])
        chains={};buckets=[defaultdict(list)for _ in FEATURES]
        for eid in events:
            c=chain_for(events,prefixes,eid,o.roles)
            if c is None:continue
            chains[eid]=c
            for fi,a in enumerate(c.alphas):
                if a is not None:buckets[fi][c.cell].append(c)
        roots=[];collisions=[];stamps=[];bs=[]
        for fi,b in enumerate(buckets):
            unique={};duplicate={};pinned={}
            for k,cs in sorted(b.items()):
                v=tuple(sorted(cs,key=lambda c:c.target));pinned[k]=v
                sample,record=classify(v,fi,events,mode)
                if sample is not None:unique[flat(k)]=sample
                if record is not None:duplicate[k]=record
            root,_=apply(None,unique,fi);proof=H(tuple(sorted(duplicate.items())));roots.append(root);collisions.append(MappingProxyType(duplicate));stamps.append(FeatureStamp(sem(root),prov(root),proof,count(root)));bs.append(MappingProxyType(pinned))
        require(body.guard.current()and o._atlas._state is state and body._state()==cut and len(o._journal)==n,'source changed during complete collision scan')
        self._publish(body,o,state,cut,n,events,prefixes,needs,entities,groups,chains,tuple(bs),tuple(roots),tuple(collisions),tuple(stamps),mode)
    def _publish(self,body,o,state,cut,n,events,prefixes,needs,entities,groups,chains,buckets,roots,collisions,stamps,mode):
        self.body=body;self.owner=o;self.state=state;self.cut=cut;self.journal_len=n;self.events=MappingProxyType(events);self.prefixes=MappingProxyType(prefixes);self.needs=MappingProxyType(needs);self.entities=MappingProxyType(entities);self.groups=MappingProxyType(groups);self.chains=MappingProxyType(chains);self.buckets=buckets;self.roots=roots;self.collisions=collisions;self.stamps=stamps;self.mode=mode;self._seal=self._refs()
    def _refs(self):return (self.body,self.owner,self.state,self.cut,self.journal_len,self.events,self.prefixes,self.needs,self.entities,self.groups,self.chains,self.buckets,self.roots,self.collisions,self.stamps,self.mode)
    def intact(self):return all(x is y for x,y in zip(self._refs(),self._seal,strict=True))
    def current(self):return self.intact()and self.body.guard.current()and self.owner._atlas._state is self.state and self.body._state()==self.cut and len(self.owner._journal)==self.journal_len
    def exact(self,other):
        return type(other)is View and self.current()and other.current()and self.body is other.body and self.state is other.state and self.cut==other.cut and self.journal_len==other.journal_len and self.mode==other.mode and self.chains==other.chains and self.prefixes==other.prefixes and self.needs==other.needs and self.entities==other.entities and self.groups==other.groups and self.buckets==other.buckets and self.collisions==other.collisions and self.stamps==other.stamps and self.events.keys()==other.events.keys()and all(self.events[k].row is other.events[k].row and all(x is y for x,y in zip(self.events[k].pins,other.events[k].pins,strict=True))for k in self.events)
    def arrays(self,feature):
        require(self.current()and feature in FEATURES,'actual current selected feature');fi=FEATURES.index(feature);rows={'fit':[],'validate':[]};groups=set();ents=set();cells=set()
        for c in leaves(self.roots[fi]):
            rows[c.part].append((c.cell,c.alphas[fi]));cells.add(c.cell);groups.update(c.groups)
            for eid in c.events:s=self.events[eid];ents.update((s.row.left,s.row.right))
        d={k:(np.array([x for x,y in sorted(v)],dtype=int).reshape(-1,6),np.array([y for x,y in sorted(v)],dtype=float))for k,v in rows.items()};support=tuple(tuple(map(int,np.unique(d['fit'][0][:,i])))for i in range(6));return d,SimpleNamespace(cells=frozenset(cells),groups=frozenset(groups),entities=frozenset(ents),support=support)
    def collision(self,feature,cell):
        require(self.current(),'actual current collision roster');return self.collisions[FEATURES.index(feature)].get(cell)
    def transient_features(self,prior,transition):
        require(type(prior)is View and prior.body is self.body and self.current()and type(transition)is Transition and transition.current()and transition.prior_state_id==id(prior.state)and transition.prior_journal_len==prior.journal_len,'actual sequential collision view transition')
        _,transient,_,_=derive(SimpleNamespace(owner=self.owner,state=prior.state),transition)
        if not transient:return ()
        # Conservative feature-level retirement for same-CAS write/revoke.
        # No missed transient collision because current final buckets differ
        # only after the actual transition has completed.
        features=set();seen={}
        for op,raw in self.owner._journal[prior.journal_len:self.journal_len]:
            if op=='write':r=Observation.parse(raw,self.owner.parameters);seen[r.source]=r
            else:
                r=seen.get(raw[0]);entry=prior.state.sources.get(raw[0]);r=r if r is not None else Observation.parse(entry.record.raw,self.owner.parameters)if entry is not None else None
            if r is not None and (r.predicate.startswith('prep-')or r.predicate.startswith('act-')):features.update(f for f,_ in r.before if f in FEATURES);features.update(f for f,_ in r.after if f in FEATURES)
        return tuple(sorted(features))
