"""Detached immutable source/index Atlas adapter for actual KnowledgeBody."""
from dataclasses import dataclass,replace
from types import MappingProxyType
from struct import pack
from ...hmce.typed_atlas.typed_atlas import Atlas,Entry,Pin,Evidence,Event,valid_name,sha
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import Observation,require
from ..purple_hkb_compact_issuance_jan01.incidence import compact_inventory
from .persistent import PMap,History,WitnessBucket,WitnessRef,H,key_wire,same_bucket

@dataclass(frozen=True,slots=True)
class State:
    sources:PMap
    heads:PMap
    index:PMap
    history:History
    orders:PMap
    epoch:int
    raw_bytes:int
    active_refs:int
    index_refs:int
    @property
    def seal(self):
        return H(b"Atlas.delta.v1"+self.sources.seal+self.heads.seal+self.index.seal+
                 self.history.seal+self.orders.seal+pack(">QQQQ",self.epoch,self.raw_bytes,self.active_refs,self.index_refs))
@dataclass(frozen=True,slots=True)
class Delta:
    # Only the actual adapter publishes this exact object; the gate compares
    # actual immutable state identity and independently reconstructed roots.
    operation:str
    source:str
    old_root:bytes
    new_root:bytes
    old_epoch:int
    new_epoch:int
    old_entry:object
    new_entry:object
    keys:tuple
    nodes:int

def observations(entry):return entry.record.identities+entry.record.observations
def ordinal(stamp,i):return (stamp<<8)|i
def refcount(a,entry):return 0 if entry is None else sum(len(a._keys(o)) for o in observations(entry))

def bootstrap(owner):
    """Validate all actual active/current/history/index source identities.

    Reuses the exact Entry, Pin, Evidence and raw objects; only immutable
    routing structures are rebuilt. Returns state, does not mutate owner.
    """
    require(type(owner)is KnowledgeBody,"typed KnowledgeBody")
    a=owner._atlas;a._check(owner._owner)
    require(not a._blocks and not a._block_versions and len(a._anchors)==len(owner._anchors)
            and all(a._anchors.get(k)is v for k,v in owner._anchors.items()),"fixed source-only HKB adapter")
    compact_inventory(owner)
    history=tuple(a._history);latest={};live={};raw=0
    for e in history:
        p=e.pin;r=e.record
        require(type(e)is Entry and type(p)is Pin and p.owner is a._owner and p.source_id==r.source_id
                and p.revision==r.revision and p.group==r.group,"invalid historical receipt")
        require(sha(r.raw)==p.raw_sha and a._claim_digest(r)==p.claim_sha,"invalid historical claim")
        a._validate_source(r)
        require(len(r.observations)==1 and type(r.observations[0])is Event,"source-only HKB adapter")
        old=latest.get(r.source_id)
        require(r.revision==(0 if old is None else old.pin.revision+1) and (old is None or old.pin.group==r.group),
                "historical source revision gap")
        latest[r.source_id]=e;raw+=len(r.raw)
    require(raw==a._raw_bytes and len(a._heads)==len(latest) and all(a._heads.get(k)is v for k,v in latest.items()),
            "incomplete historical source heads")
    i=0
    for op,data in owner._journal:
        if op=="write":
            require(i<len(history) and history[i].record.raw==data,"journal/history order")
            e=history[i];live[e.pin.source_id]=e;i+=1
        else:
            require(op=="revoke" and type(data)is tuple and live.get(data[0])is not None
                    and _receipt(live[data[0]].pin)==data,"journal revoke receipt")
            del live[data[0]]
    require(i==len(history) and len(live)==len(a._sources) and all(a._sources.get(k)is v for k,v in live.items())
            and a.epoch==len(a._anchors)+len(owner._journal),"incomplete source journal/epoch")
    orders=[];groups={};positions={};active_refs=0;index_refs=0
    for stamp,e in enumerate(history):
        if a._sources.get(e.pin.source_id)is not e:continue
        orders.append((e.pin.source_id,stamp));active_refs+=len(observations(e))
        for j,o in enumerate(observations(e)):
            keys=a._keys(o);witness=None;ref=None
            for key in keys:
                pos=positions.get(key,0);rows=a._index.get(key,())
                require(pos<len(rows),"incomplete exact Atlas index")
                w=rows[pos]
                require(w.pin is e.pin and w.observation is o and (witness is None or witness is w),"displaced exact Atlas evidence")
                if witness is None:witness=w;ref=WitnessRef.make(ordinal(stamp,j),w)
                positions[key]=pos+1;groups.setdefault(key,[]).append(ref);index_refs+=1
    require(len(positions)==len(a._index) and all(len(rows)==positions.get(k,0) for k,rows in a._index.items()),
            "unregistered Atlas index membership")
    return State(PMap.bulk(a._sources.items()),PMap.bulk(a._heads.items()),
                 PMap.bulk((k,WitnessBucket.make(v))for k,v in groups.items()),History(PMap.bulk(enumerate(history))),
                 PMap.bulk(orders),a.epoch,a._raw_bytes,active_refs,index_refs)

class PersistentAtlas(Atlas):
    @classmethod
    def attach(cls,owner,*,share_metadata=False):
        old=owner._atlas;require(type(old)is Atlas and type(owner._active)is dict and type(owner._journal)is list,"fresh unguarded stock Atlas required")
        state=bootstrap(owner)
        if share_metadata and len(state.sources)==len(state.heads):state=replace(state,heads=state.sources)
        a=cls.__new__(cls)
        for k in ("_owner","_execution","_limits","_active"):setattr(a,k,getattr(old,k))
        for k in ("_anchors","_cat","_param","_events","_blocks","_block_versions"):
            setattr(a,k,MappingProxyType(dict(getattr(old,k))))
        a._state=state;a._last_delta=None;a._share_metadata=bool(share_metadata)
        # The detached owner has one authority; pre-existing live Pin/Entry
        # refs remain exact, old mutable authority is retired.
        old.close(owner._owner);owner._atlas=a
        return a
    @property
    def _sources(self):return self._state.sources
    @property
    def _heads(self):return self._state.heads
    @property
    def _index(self):return self._state.index
    @property
    def _history(self):return self._state.history
    @property
    def epoch(self):return self._state.epoch
    @property
    def _raw_bytes(self):return self._state.raw_bytes
    def mint(self,owner,opaque_id):
        self._check(owner);require(opaque_id in self._anchors,"fixed anchor inventory")
        return self._anchors[opaque_id]
    def _stage(self,s,old,new):
        staged={};nodes=0;refs=s.index_refs
        def get(key):
            if key not in staged:
                bucket=s.index.get(key);staged[key]=WitnessBucket.make(()) if bucket is None else bucket
            return staged[key]
        if old is not None:
            stamp=s.orders[old.pin.source_id]
            for i,o in enumerate(observations(old)):
                for key in self._keys(o):
                    bucket=get(key);staged[key],c=bucket.delete(ordinal(stamp,i),old.pin,o);nodes+=c;refs-=1
        if new is not None:
            stamp=len(s.history)
            for i,o in enumerate(observations(new)):
                ref=WitnessRef.make(ordinal(stamp,i),Evidence(new.pin,o))
                for key in self._keys(o):
                    staged[key],c=get(key).add(ref);nodes+=c;refs+=1
        index=s.index;keys=tuple(sorted(staged,key=key_wire));intern={}
        for key in keys:
            bucket=staged[key]
            if self._share_metadata and len(bucket):
                other=intern.get(bucket.seal)
                if other is None:intern[bucket.seal]=bucket
                else:same_bucket(other,bucket);bucket=other
            if len(bucket):index,c=index.set(key,bucket)
            else:index,c=index.delete(key)
            nodes+=c
        require(len(index)<=self._limits.index_keys and refs<=self._limits.index_refs,"sparse evidence index allocation cap")
        return index,refs,keys,nodes
    def _publish(self,prior,new,op,sid,old,entry,keys,nodes):
        require(self._state is prior and new.epoch==prior.epoch+1,"stale internal Atlas CAS")
        delta=Delta(op,sid,prior.seal,new.seal,prior.epoch,new.epoch,old,entry,keys,nodes)
        self._state=new;self._last_delta=delta
    def register(self,owner,r,*,expected_prior=None):
        self._check(owner);self._validate_source(r)
        require(len(r.observations)==1 and type(r.observations[0])is Event,"source-only HKB adapter")
        s=self._state;prior=s.heads.get(r.source_id);old=s.sources.get(r.source_id)
        if prior is not None and old is not None and type(expected_prior)is int and expected_prior==prior.pin.revision and r==old.record:
            return old.pin
        if prior is None:
            require(expected_prior is None and r.revision==0 and len(s.heads)<self._limits.sources,"new source must begin at revision0")
        else:
            require(type(expected_prior)is int and expected_prior==prior.pin.revision and r.revision==prior.pin.revision+1
                    and r.group==prior.pin.group,"stale/conflicting source revision or independence group")
        require(len(s.history)<self._limits.revisions and s.raw_bytes+len(r.raw)<=self._limits.source_bytes,"source history allocation cap")
        p=Pin(owner,r.source_id,r.revision,r.group,sha(r.raw),self._claim_digest(r));entry=Entry(p,r)
        active=s.active_refs-(0 if old is None else len(observations(old)))+len(observations(entry))
        require(active<=self._limits.active_evidence,"active evidence allocation cap")
        sources,n1=s.sources.set(r.source_id,entry)
        if self._share_metadata and s.sources is s.heads:heads,n2=sources,0
        else:
            heads,n2=s.heads.set(r.source_id,entry)
            if self._share_metadata and len(sources)==len(heads):heads=sources
        history,n3=s.history.append(entry);orders,n4=s.orders.set(r.source_id,len(s.history))
        index,refs,keys,n5=self._stage(s,old,entry)
        out=State(sources,heads,index,history,orders,s.epoch+1,s.raw_bytes+len(r.raw),active,refs)
        self._publish(s,out,"write",r.source_id,old,entry,keys,n1+n2+n3+n4+n5)
        return p
    def revoke(self,owner,pin):
        self._check(owner);require(self.current(owner,pin),"stale/foreign source revocation")
        s=self._state;old=s.sources[pin.source_id];index,refs,keys,n3=self._stage(s,old,None)
        sources,n1=s.sources.delete(pin.source_id);orders,n2=s.orders.delete(pin.source_id)
        out=State(sources,s.heads,index,s.history,orders,s.epoch+1,s.raw_bytes,s.active_refs-len(observations(old)),refs)
        self._publish(s,out,"revoke",pin.source_id,old,None,keys,n1+n2+n3)
    def identity_evidence(self,owner,a):return tuple(super().identity_evidence(owner,a))
    def parameter(self,owner,a,axis):
        view=super().parameter(owner,a,axis)
        return replace(view,evidence=tuple(view.evidence))
    def set_block(self,*args,**kwargs):raise ValueError("source-only HKB adapter")
    transform=set_block;reclaim_stale_block=set_block
    def allocation(self,owner):
        self._check(owner);s=self._state
        return dict(identities=len(self._anchors),active_sources=len(s.sources),source_heads=len(s.heads),revisions=len(s.history),
                    source_bytes=s.raw_bytes,index_keys=len(s.index),index_refs=s.index_refs,blocks=0,block_keys=0,block_tombstones=0,
                    coordinates=0,stale_blocks=0,epoch=s.epoch)
