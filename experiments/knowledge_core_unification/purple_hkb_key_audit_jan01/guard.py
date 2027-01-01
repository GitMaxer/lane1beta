"""Exact per-operation logical key authorization over rollback-tracked containers.

Authorization is generated from parsed source rows and existing receipt-bound
old rows, never from a caller's diff. Structural replacement of populated
nested containers is forbidden. Trusted owner/Atlas code and exclusive
in-process discipline remain the boundary; no arbitrary Python reflection.
"""
from types import MappingProxyType
from ..hkb.contract import require
from ..purple_hkb_delta_issuance_jan01.guard import (
    Tracker,GuardMap,GuardSet,GuardJournal,OwnerGuard,
)

class AuditTracker(Tracker):
    def __init__(self,owner):
        super().__init__();self.owner=owner;self.allowed=None;self.rejected=False
        self.op_mutations=0;self.journal_count=0;self.total_mutations=0
    def begin(self):
        super().begin();self.allowed=None;self.rejected=False
        self.op_mutations=0;self.journal_count=0;self.total_mutations=0
    def authorize(self,coords):
        require(self.open and self.allowed is None and not self.rejected,"key audit operation order")
        self.allowed=frozenset(coords);self.op_mutations=0;self.journal_count=0
    def reject(self,msg):
        self.rejected=True;raise ValueError(msg)
    def remember(self,obj,key,label,tag):
        super().before(obj,key,label,tag)
    def before(self,obj,key,label,tag=None):
        if not self.open:
            return super().before(obj,key,label,tag)
        if self.allowed is None or (label,tag,key) not in self.allowed:
            self.reject("unregistered precise mutation key")
        target=getattr(self.owner,"_"+label)
        if tag is not None:target=target.get(tag)
        if obj is not target:self.reject("detached guarded container mutation")
        self.remember(obj,key,label,tag)
        self.op_mutations+=1;self.total_mutations+=1
    def journal_append(self):
        if not self.open:
            self.poisoned=True;raise ValueError("unmanaged journal mutation")
        if self.allowed is None or self.journal_count!=0:self.reject("unregistered journal append")
        self.journal_count+=1
    def end_operation(self,changed):
        require(self.allowed is not None and not self.rejected,"key audit rejected operation")
        require(self.journal_count==int(changed),"source journal operation count")
        require(changed or self.op_mutations==0,"mutated replay operation")
        self.allowed=None
    def finish(self):
        require(self.allowed is None and not self.rejected,"unfinished key audit")
        super().finish()
    def rollback(self):
        super().rollback();self.allowed=None;self.rejected=False

class AuditMap(GuardMap):
    def structural(self):return self.tag is None and self.label in ("postings","members")
    def __setitem__(self,k,v):
        if not self.structural():return super().__setitem__(k,v)
        self.tracker.before(self,k,self.label,self.tag)
        exact=dict if self.label=="postings" else set
        if k in self or type(v)is not exact or bool(v):
            self.tracker.reject("unregistered structural replacement")
        dict.__setitem__(self,k,self._wrap(k,v))
    def __delitem__(self,k):
        if not self.structural():return super().__delitem__(k)
        self.tracker.before(self,k,self.label,self.tag)
        if k not in self or bool(self[k]):
            self.tracker.reject("unregistered structural deletion")
        dict.__delitem__(self,k)

class AuditJournal(GuardJournal):
    def append(self,value):
        self.tracker.journal_append();super().append(value)
    def _deny(self,*args,**kwargs):
        if self.tracker.open:self.tracker.reject("journal is append-only")
        self.tracker.poisoned=True;raise ValueError("journal is append-only")
    __setitem__=__delitem__=extend=insert=pop=remove=clear=sort=reverse=__iadd__=__imul__=_deny

class AuditOwnerGuard(OwnerGuard):
    tracker_type=AuditTracker
    def __init__(self,owner):
        self.owner=owner;self.atlas=owner._atlas;self.token=owner._owner
        self.tracker=self.tracker_type(owner);t=self.tracker
        owner._active=AuditMap(owner._active,t,"active")
        owner._postings=AuditMap(owner._postings,t,"postings",
                                 factory=lambda k,v:AuditMap(v,t,"postings",k))
        owner._counts=AuditMap(owner._counts,t,"counts")
        owner._members=AuditMap(owner._members,t,"members",
                                factory=lambda k,v:GuardSet(v,t,"members",k))
        owner._anchors=MappingProxyType(dict(owner._anchors))
        self.maps=tuple(getattr(owner,k) for k in ("_active","_postings","_counts","_members","_anchors"))
        self.roles=owner.roles;self.parameters=owner.parameters;self.limits=self.atlas._limits
        self.fields=(owner._minimum,owner._deep,owner._fast)
        owner._journal=AuditJournal(owner._journal,self.tracker);self.journal=owner._journal
        self._freeze(copy=True)
    def check_owner(self):
        require(self.owner._atlas is self.atlas and self.owner._owner is self.token
                and self.owner.roles is self.roles and self.owner.parameters is self.parameters
                and (self.owner._minimum,self.owner._deep,self.owner._fast)==self.fields
                and all(getattr(self.owner,k) is v for k,v in zip(("_active","_postings","_counts","_members","_anchors"),self.maps))
                and self.owner._journal is self.journal and self.atlas._limits is self.limits,
                "changed guarded owner container")
    def finish(self):
        self.check_owner();super().finish()
    def rollback(self,snapshot):
        # Restore identities if trusted implementation accidentally replaced
        # a whole owner container during the managed call.
        for k,v in zip(("_active","_postings","_counts","_members","_anchors"),self.maps):
            setattr(self.owner,k,v)
        self.owner._journal=self.journal;self.owner._atlas=self.atlas;self.owner._owner=self.token
        self.owner.roles=self.roles;self.owner.parameters=self.parameters
        self.owner._minimum,self.owner._deep,self.owner._fast=self.fields
        self.atlas._limits=self.limits
        super().rollback(snapshot)
