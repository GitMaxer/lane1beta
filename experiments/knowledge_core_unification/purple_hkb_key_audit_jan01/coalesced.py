"""Experimental first-preimage rollback log; exact same key/Atlas audit.

Each physical container+key independently restores its original value.
Top-level nested-map references and each nested object's first mutations are
restored separately; intermediate-created objects can be discarded. No
in-place mutation of stored immutable rows/Pin is admitted.
"""
from ..hkb.contract import require
from ..purple_hkb_delta_issuance_jan01.guard import _MISSING
from .guard import AuditTracker,AuditOwnerGuard
from .issuance import Gate

class FirstTracker(AuditTracker):
    def begin(self):
        super().begin();self.undo={}
    def remember(self,obj,key,label,tag):
        self.touched[label].add(key if tag is None else tag)
        record=self.undo.get(id(obj))
        if record is None:
            record=(obj,{});self.undo[id(obj)]=record
        images=record[1]
        if key not in images:
            images[key]=obj.get(key,_MISSING) if isinstance(obj,dict) else key in obj
    def finish(self):
        require(self.allowed is None and not self.rejected,"unfinished key audit")
        self.last_unique=sum(len(rows) for _,rows in self.undo.values())
        self.open=False;self.undo={}
    def rollback(self):
        for obj,images in reversed(self.undo.values()):
            for key,old in reversed(images.items()):
                if isinstance(obj,dict):
                    if old is _MISSING:
                        if key in obj:dict.__delitem__(obj,key)
                    else:dict.__setitem__(obj,key,old)
                else:
                    if old:set.add(obj,key)
                    else:set.discard(obj,key)
        self.last_unique=sum(len(rows) for _,rows in self.undo.values())
        self.open=False;self.undo={};self.allowed=None;self.rejected=False

class FirstGuard(AuditOwnerGuard):
    tracker_type=FirstTracker

class CoalescedGate(Gate):
    guard_type=FirstGuard
