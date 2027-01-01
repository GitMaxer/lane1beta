"""Independent expected path-copy root reconstruction per actual receipt.

No trust in caller-declared touched keys or token alone. The issued internal
receipt must match exact old/current immutable state, real typed old/new
Entry, and independently reconstructed source/head/history/orders/index
roots. Reference parity detects equal-content replacement of untouched
Evidence/Pin/Entry; shared subtrees are skipped by identity.
"""
from ..hkb.contract import Observation,require
from .atlas import PersistentAtlas,Delta,State,observations,ordinal,refcount
from .persistent import WitnessBucket,WitnessRef,same_map,same_bucket,key_wire

class DeltaAudit:
    def __init__(self,owner):
        self.owner=owner;self.a=owner._atlas;require(type(self.a)is PersistentAtlas,"typed immutable Atlas")
        self.state=self.a._state;self.last=self.a._last_delta
        self.fixed=tuple((k,getattr(self.a,k)) for k in ("_anchors","_cat","_param","_events","_blocks","_block_versions"))
        self.paths=0;self.nodes=0;self.changed_keys=0;self.receipts=0
    def before(self,sid):
        require(self.a._state is self.state and self.a._last_delta is self.last,"unregistered Atlas state change")
        old=self.state.sources.get(sid);active=self.owner._active.get(sid)
        require((old is None)==(active is None),"source entry preimage disagreement")
        if old is not None:require(old.pin is active[0] and self.state.heads.get(sid)is old,"old exact source entry/head disagreement")
        return old
    def replay(self):
        require(self.a._state is self.state and self.a._last_delta is self.last,"unregistered Atlas replay mutation")
    def write(self,sid,old,row):
        entry=self.a._sources[sid];p,current=self.owner._active[sid];r=entry.record
        from hashlib import sha256
        require(entry.pin is p and self.a._heads.get(sid)is entry and current==row
                and sha256(r.raw).hexdigest()==p.raw_sha and self.a._claim_digest(r)==p.claim_sha
                and Observation.parse(r.raw,self.owner.parameters)==row and self.owner._source(row,r.raw)==r,
                "changed exact typed source receipt")
        self._verify("write",sid,old,entry)
    def revoke(self,sid,old):
        require(old is not None and sid not in self.a._sources and self.a._heads.get(sid)is old,"revoked exact source entry/head disagreement")
        self._verify("revoke",sid,old,None)
    def _verify(self,op,sid,old,new):
        before=self.state;after=self.a._state;d=self.a._last_delta
        require(type(after)is State and type(d)is Delta and d is not self.last and d.operation==op and d.source==sid
                and d.old_entry is old and d.new_entry is new and d.old_root==before.seal and d.new_root==after.seal
                and d.old_epoch==before.epoch and d.new_epoch==after.epoch==before.epoch+1,
                "unregistered internal Atlas receipt")
        def exact(k,x,y):require(x is y,"changed exact persistent Entry identity")
        def integer(k,x,y):require(type(x)is int and type(y)is int and x==y,"changed exact source order")
        if new is None:
            sources,_=before.sources.delete(sid);orders,_=before.orders.delete(sid)
            heads=before.heads;history=before.history
            require(after.heads is heads and after.history is history,"unexpected revoke head/history replacement")
        else:
            sources,_=before.sources.set(sid,new);heads,_=before.heads.set(sid,new)
            history,_=before.history.append(new);orders,_=before.orders.set(sid,len(before.history))
        self.paths+=same_map(sources,after.sources,exact)+same_map(heads,after.heads,exact)
        self.paths+=same_map(history.mapping,after.history.mapping,exact)+same_map(orders,after.orders,integer)
        # Reconstruct the changed buckets from exact old Evidence identities
        # and actual new Evidence refs, not from the published diff.
        staged={}
        def get(k):
            if k not in staged:
                b=before.index.get(k);staged[k]=WitnessBucket.make(()) if b is None else b
            return staged[k]
        if old is not None:
            stamp=before.orders[sid]
            for i,o in enumerate(observations(old)):
                for k in self.a._keys(o):staged[k],_=get(k).delete(ordinal(stamp,i),old.pin,o)
        if new is not None:
            for i,o in enumerate(observations(new)):
                order=ordinal(len(before.history),i);shared=None
                for k in self.a._keys(o):
                    actual=after.index.get(k);require(actual is not None,"missing new Atlas evidence key")
                    ref=actual.at(order)
                    require(type(ref)is WitnessRef and ref.evidence.pin is new.pin and ref.evidence.observation is o
                            and ref.digest==WitnessRef.make(order,ref.evidence).digest and (shared is None or shared is ref),
                            "changed exact new Atlas witness identity")
                    shared=ref;staged[k],_=get(k).add(ref)
        index=before.index
        keys=tuple(sorted(staged,key=key_wire));require(keys==d.keys,"forged Atlas changed-key receipt")
        for k in keys:
            b=staged[k]
            if len(b):index,_=index.set(k,b)
            else:index,_=index.delete(k)
        def bucket(k,x,y):
            if k not in staged:require(x is y,"unregistered Atlas witness bucket replacement")
            else:self.paths+=same_bucket(x,y)
        self.paths+=same_map(index,after.index,bucket)
        # Direct counters derived from actual receipt content independently.
        active=before.active_refs-(0 if old is None else len(observations(old)))+(0 if new is None else len(observations(new)))
        refs=before.index_refs-refcount(self.a,old)+refcount(self.a,new)
        raw=before.raw_bytes+(0 if new is None else len(new.record.raw))
        expected=State(sources,heads,index,history,orders,before.epoch+1,raw,active,refs)
        require(expected.seal==after.seal,"persistent Atlas state root mismatch")
        self.nodes+=d.nodes;self.changed_keys+=len(keys);self.receipts+=1;self.state=after;self.last=d
    def validate(self):
        self.replay()
        require(all(getattr(self.a,k)is v for k,v in self.fixed),"unregistered Atlas schema/index mutation")
        return dict(atlas_authenticated_receipts=self.receipts,atlas_verified_paths=self.paths,atlas_path_nodes=self.nodes,
                    atlas_changed_index_keys=self.changed_keys,atlas_state_root=self.state.seal.hex())
