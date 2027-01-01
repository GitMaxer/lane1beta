"""Wave7 precise owner mutation guard over immutable Atlas state CAS."""
from ..hkb.contract import require
from ..purple_hkb_delta_issuance_jan01.guard import ATLAS_MAPS
from ..purple_hkb_key_audit_jan01.guard import AuditOwnerGuard
from .atlas import PersistentAtlas,State

class PersistentGuard(AuditOwnerGuard):
    def __init__(self,owner):
        require(type(owner._atlas)is PersistentAtlas,"attached immutable Atlas required")
        super().__init__(owner)
    def _freeze(self,copy=False):
        require(type(self.atlas._state)is State,"typed immutable Atlas state")
        self.atlasmaps=tuple(getattr(self.atlas,k) for k in ATLAS_MAPS)
        self.history=self.atlas._history;self.epoch=self.atlas.epoch;self.raw_bytes=self.atlas._raw_bytes
        self.journal_len=len(self.journal);self.state=self.atlas._state;self.last_delta=self.atlas._last_delta
    def current(self):
        return super().current() and self.atlas._state is self.state and self.atlas._last_delta is self.last_delta
    def begin(self):
        require(self.current(),"foreign, stale or unmanaged owner")
        snapshot=(self.atlas._state,self.atlas._last_delta,self.atlas._active,self.atlasmaps,len(self.journal))
        self.tracker.begin();return snapshot
    def rollback(self,snapshot):
        state,last,active,fixed,journal_len=snapshot
        for k,v in zip(("_active","_postings","_counts","_members","_anchors"),self.maps):setattr(self.owner,k,v)
        self.owner._journal=self.journal;self.owner._atlas=self.atlas;self.owner._owner=self.token
        self.owner.roles=self.roles;self.owner.parameters=self.parameters
        self.owner._minimum,self.owner._deep,self.owner._fast=self.fields
        self.atlas._limits=self.limits
        self.tracker.rollback()
        for k,v in zip(ATLAS_MAPS,fixed):
            if k not in ("_index","_sources","_heads"):setattr(self.atlas,k,v)
        self.atlas._state=state;self.atlas._last_delta=last;self.atlas._active=active
        list.__delitem__(self.journal,slice(journal_len,None))
        self.owner._cache.clear();self.owner._used=0;self._freeze()
