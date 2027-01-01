"""Experimental exclusive in-process KnowledgeBody transaction gate.

Guarded containers police normal mutation paths, not malicious Python
reflection or direct base-class calls. Atlas maps are immutable views; its
legitimate register/revoke replace maps and can be rolled back by reference.
"""
from types import MappingProxyType
from collections import defaultdict

_MISSING=object()

class Tracker:
    def __init__(self):
        self.open=False;self.poisoned=False;self.undo=[];self.touched=defaultdict(set)
    def begin(self):
        if self.open or self.poisoned:raise ValueError("untrusted owner mutation")
        self.open=True;self.undo=[];self.touched=defaultdict(set)
    def before(self,obj,key,label,tag=None):
        if not self.open:
            self.poisoned=True;raise ValueError("unmanaged owner mutation")
        self.touched[label].add(key if tag is None else tag)
        if isinstance(obj,dict):self.undo.append((obj,key,obj.get(key,_MISSING)))
        else:self.undo.append((obj,key,key in obj))
    def rollback(self):
        for obj,key,old in reversed(self.undo):
            if isinstance(obj,dict):
                if old is _MISSING:
                    if key in obj:dict.__delitem__(obj,key)
                else:dict.__setitem__(obj,key,old)
            else:
                if old:set.add(obj,key)
                else:set.discard(obj,key)
        self.open=False;self.undo=[]
    def finish(self):
        self.open=False;self.undo=[]

class GuardMap(dict):
    def __init__(self,src,tracker,label,tag=None,factory=None):
        super().__init__()
        self.tracker=tracker;self.label=label;self.tag=tag;self.factory=factory
        for k,v in src.items():dict.__setitem__(self,k,self._wrap(k,v))
    def _wrap(self,k,v):return self.factory(k,v) if self.factory else v
    def __setitem__(self,k,v):
        self.tracker.before(self,k,self.label,self.tag);dict.__setitem__(self,k,self._wrap(k,v))
    def __delitem__(self,k):
        self.tracker.before(self,k,self.label,self.tag);dict.__delitem__(self,k)
    def pop(self,k,*args):
        if k not in self:
            if args:return args[0]
            raise KeyError(k)
        v=self[k];del self[k];return v
    def popitem(self):
        k=next(reversed(self));return k,self.pop(k)
    def clear(self):
        for k in tuple(self):del self[k]
    def setdefault(self,k,default=None):
        if k not in self:self[k]=default
        return self[k]
    def update(self,*args,**kwargs):
        for k,v in dict(*args,**kwargs).items():self[k]=v
    def __ior__(self,other):self.update(other);return self

class GuardSet(set):
    def __init__(self,src,tracker,label,tag):
        super().__init__(src);self.tracker=tracker;self.label=label;self.tag=tag
    def add(self,k):
        self.tracker.before(self,k,self.label,self.tag);set.add(self,k)
    def remove(self,k):
        self.tracker.before(self,k,self.label,self.tag);set.remove(self,k)
    def discard(self,k):
        if k in self:self.remove(k)
    def clear(self):
        for k in tuple(self):self.remove(k)
    def pop(self):
        k=next(iter(self));self.remove(k);return k
    def update(self,*args):
        for a in args:
            for k in a:self.add(k)
    def intersection_update(self,*args):
        for k in tuple(self):
            if not all(k in a for a in args):self.remove(k)
    def difference_update(self,*args):
        for k in tuple(self):
            if any(k in a for a in args):self.remove(k)
    def symmetric_difference_update(self,other):
        for k in set(other):
            if k in self:self.remove(k)
            else:self.add(k)
    def __ior__(self,other):self.update(other);return self
    def __iand__(self,other):self.intersection_update(other);return self
    def __isub__(self,other):self.difference_update(other);return self
    def __ixor__(self,other):self.symmetric_difference_update(other);return self

class GuardJournal(list):
    def __init__(self,src,tracker):
        super().__init__(src);self.tracker=tracker
    def append(self,value):
        if not self.tracker.open:
            self.tracker.poisoned=True;raise ValueError("unmanaged journal mutation")
        list.append(self,value)
    def _deny(self,*args,**kwargs):
        self.tracker.poisoned=True;raise ValueError("journal is append-only")
    __setitem__=__delitem__=extend=insert=pop=remove=clear=sort=reverse=__iadd__=__imul__=_deny

ATLAS_MAPS=("_index","_sources","_heads","_anchors","_cat","_param","_events","_blocks","_block_versions")
ATLAS_SNAPSHOT=ATLAS_MAPS+("_history","_raw_bytes","epoch","_active")

class OwnerGuard:
    def __init__(self,owner):
        self.owner=owner;self.atlas=owner._atlas;self.token=owner._owner
        self.tracker=Tracker();t=self.tracker
        owner._active=GuardMap(owner._active,t,"active")
        owner._postings=GuardMap(owner._postings,t,"postings",
                                factory=lambda k,v:GuardMap(v,t,"postings",k))
        owner._counts=GuardMap(owner._counts,t,"counts")
        owner._members=GuardMap(owner._members,t,"members",
                               factory=lambda k,v:GuardSet(v,t,"members",k))
        owner._anchors=MappingProxyType(dict(owner._anchors))
        self.maps=tuple(getattr(owner,k) for k in ("_active","_postings","_counts","_members","_anchors"))
        self.roles=owner.roles;self.parameters=owner.parameters;self.limits=self.atlas._limits
        self.fields=(owner._minimum,owner._deep,owner._fast)
        owner._journal=GuardJournal(owner._journal,self.tracker)
        self.journal=owner._journal
        self._freeze(copy=True)
    def _freeze(self,copy=False):
        for k in ATLAS_MAPS:
            value=getattr(self.atlas,k)
            if not isinstance(value,MappingProxyType):
                setattr(self.atlas,k,MappingProxyType(dict(value) if copy else value))
        self.atlasmaps=tuple(getattr(self.atlas,k) for k in ATLAS_MAPS)
        self.history=self.atlas._history;self.epoch=self.atlas.epoch;self.raw_bytes=self.atlas._raw_bytes
        self.journal_len=len(self.journal)
    def current(self):
        try:
            self.atlas._check(self.token)
            return (not self.tracker.poisoned and not self.tracker.open
                    and self.owner._atlas is self.atlas and self.owner._owner is self.token
                    and self.owner.roles is self.roles and self.owner.parameters is self.parameters and self.atlas._limits is self.limits and
                    (self.owner._minimum,self.owner._deep,self.owner._fast)==self.fields
                    and all(getattr(self.owner,k) is v for k,v in zip(("_active","_postings","_counts","_members","_anchors"),self.maps))
                    and all(getattr(self.atlas,k) is v for k,v in zip(ATLAS_MAPS,self.atlasmaps))
                    and self.atlas._history is self.history and self.atlas.epoch==self.epoch and self.atlas._raw_bytes==self.raw_bytes
                    and self.owner._journal is self.journal and len(self.journal)==self.journal_len)
        except (ValueError,TypeError,AttributeError):return False
    def begin(self):
        if not self.current():raise ValueError("foreign, stale or unmanaged owner")
        snapshot=tuple(getattr(self.atlas,k) for k in ATLAS_SNAPSHOT)
        self.tracker.begin()
        return snapshot,len(self.journal)
    def rollback(self,snapshot):
        atlas,journal_len=snapshot
        self.tracker.rollback()
        for k,v in zip(ATLAS_SNAPSHOT,atlas):setattr(self.atlas,k,v)
        list.__delitem__(self.journal,slice(journal_len,None))
        # Derived chart cache is optional; clearing does not change facts.
        self.owner._cache.clear();self.owner._used=0
        self._freeze()
    def finish(self):
        self._freeze();self.tracker.finish()
