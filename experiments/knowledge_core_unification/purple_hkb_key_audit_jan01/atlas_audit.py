"""Audit actual immutable Atlas map replacement once per source batch.

No all-source duplicate: scan untouched old entries by object identity, and
verify exact changed evidence order against old tuple references plus genuine
new source Entry objects. O(N) identity scan is deliberate until Atlas
exposes independently authenticated persistent deltas.
"""
from hashlib import sha256
from ..hkb.contract import Observation,require

class AtlasAudit:
    def __init__(self,owner):
        self.owner=owner;self.a=owner._atlas
        self.index=self.a._index;self.sources=self.a._sources;self.heads=self.a._heads
        self.history=self.a._history;self.raw=self.a._raw_bytes
        self.fixed=tuple((k,getattr(self.a,k)) for k in ("_anchors","_cat","_param","_events","_blocks","_block_versions"))
        self.latest={};self.head_updates={};self.keys=set();self.writes=[];self.serial=0
    def before(self,sid):
        old=self.a._sources.get(sid);active=self.owner._active.get(sid)
        require((old is None)==(active is None),"source entry preimage disagreement")
        if old is not None:require(old.pin is active[0] and self.a._heads.get(sid) is old,
                                   "old exact source entry/head disagreement")
        return old
    def _keys(self,entry):
        if entry is not None:
            for o in entry.record.identities+entry.record.observations:
                self.keys.update(self.a._keys(o))
    def write(self,sid,old,row):
        entry=self.a._sources[sid];pin,current=self.owner._active[sid];record=entry.record
        require(entry.pin is pin and self.a._heads.get(sid) is entry and current==row,
                "changed exact source entry/head disagreement")
        require(sha256(record.raw).hexdigest()==pin.raw_sha and self.a._claim_digest(record)==pin.claim_sha
                and Observation.parse(record.raw,self.owner.parameters)==row and self.owner._source(row,record.raw)==record,
                "changed exact typed source receipt")
        self._keys(old);self._keys(entry);self.serial+=1
        self.latest[sid]=(self.serial,entry);self.head_updates[sid]=entry;self.writes.append(entry)
    def revoke(self,sid,old):
        require(old is not None and sid not in self.a._sources and self.a._heads.get(sid) is old,
                "revoked exact source entry/head disagreement")
        self._keys(old);self.serial+=1;self.latest[sid]=(self.serial,None)
    @staticmethod
    def mapping(before,after,changes):
        for k,v in before.items():
            if k not in changes:require(after.get(k) is v,"unregistered Atlas source/head replacement")
        count=len(before)
        for k,v in changes.items():
            count+=(v is not None)-(k in before)
            require((after.get(k) is v) if v is not None else (k not in after),"changed Atlas source/head identity")
        require(len(after)==count,"unregistered Atlas source/head addition")
    def validate(self):
        require(all(getattr(self.a,k) is v for k,v in self.fixed),"unregistered Atlas schema/index mutation")
        latest={sid:entry for sid,(_,entry) in self.latest.items()}
        self.mapping(self.sources,self.a._sources,latest);self.mapping(self.heads,self.a._heads,self.head_updates)
        h=self.a._history
        require(len(h)==len(self.history)+len(self.writes)
                and all(h[i] is v for i,v in enumerate(self.history))
                and all(h[len(self.history)+i] is v for i,v in enumerate(self.writes)),
                "unregistered Atlas history replacement")
        require(self.a._raw_bytes==self.raw+sum(len(entry.record.raw) for entry in self.writes),
                "unregistered Atlas raw history allocation")
        after=self.a._index
        for key,rows in self.index.items():
            if key not in self.keys:require(after.get(key) is rows,"unregistered Atlas witness index replacement")
        tails={}
        for _,entry in sorted(self.latest.values(),key=lambda value:value[0]):
            if entry is None:continue
            for o in entry.record.identities+entry.record.observations:
                for key in self.a._keys(o):tails.setdefault(key,[]).append((entry.pin,o))
        count=len(self.index);refs={}
        for key in self.keys:
            actual=after.get(key,());j=0
            for w in self.index.get(key,()):
                if w.pin.source_id in latest:continue
                require(j<len(actual) and actual[j] is w,"changed unrelated Atlas witness identity");j+=1
            for p,o in tails.get(key,()):
                require(j<len(actual) and actual[j].pin is p and actual[j].observation is o,
                        "changed exact Atlas witness ordering")
                # One evidence object is shared by all actual index keys for
                # its exact observation. Equal-valued copies are not accepted.
                ref=(id(p),id(o));require(refs.setdefault(ref,actual[j]) is actual[j],"displaced Atlas witness reference")
                j+=1
            require(j==len(actual) and (key in after)==(j>0),"incomplete changed Atlas witness inventory")
            count+=(j>0)-(key in self.index)
        require(len(after)==count,"unregistered Atlas witness index addition")
        return dict(atlas_index_keys_scanned=len(self.index),atlas_source_keys_scanned=len(self.sources),
                    atlas_history_entries_scanned=len(self.history),atlas_changed_index_keys=len(self.keys))
