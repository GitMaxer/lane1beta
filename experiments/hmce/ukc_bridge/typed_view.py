"""Experimental, read-only UKC answer + typed HMCE atlas view.

Explicit local identity correspondence, not an external identity proof. No
projection or mutation of native sensory coordinates, no speech authority.
"""
from __future__ import annotations
from dataclasses import dataclass
from knowledge_core import KnowledgeCore, Cue
from typed_atlas import Atlas, Owner, Anchor, Pin

@dataclass(frozen=True, eq=False)
class Binding:
    ukc_id: str
    ukc_digest: str
    anchor: Anchor
    witness: Pin

@dataclass(frozen=True)
class TypedView:
    status: str
    ukc_answer: object
    binding: Binding | None = None
    categories: tuple = ()
    parameters: tuple = ()
    @property
    def execution_permitted(self): return False

class TypedKnowledgeView:
    def __init__(self, core: KnowledgeCore, atlas: Atlas, owner: Owner, cap=4096):
        if type(core) is not KnowledgeCore or type(atlas) is not Atlas or type(owner) is not Owner or type(cap) is not int or not 1<=cap<=65536:
            raise ValueError("exact local owners and bounded correspondence")
        atlas.allocation(owner)
        self.core, self.atlas, self.owner, self.cap=core,atlas,owner,cap
        self._bindings={}
    def _valid(self, b):
        try:
            return (type(b) is Binding and self._bindings.get(b.ukc_id) is b
                    and self.core.anchors.digest(b.ukc_id)==b.ukc_digest
                    and self.atlas.current(self.owner,b.witness)
                    and any(x.pin is b.witness for x in self.atlas.identity_evidence(self.owner,b.anchor)))
        except (ValueError, KeyError): return False
    def bind(self, ukc_id, anchor, witness):
        if type(ukc_id) is not str or type(anchor) is not Anchor or anchor.opaque_id!=ukc_id:
            raise ValueError("explicit matching local opaque identity required")
        digest=self.core.anchors.digest(ukc_id)
        if not self.atlas.current(self.owner,witness) or not any(e.pin is witness for e in self.atlas.identity_evidence(self.owner,anchor)):
            raise ValueError("current identity occurrence required")
        prev=self._bindings.get(ukc_id)
        if prev is not None:
            if prev.anchor is not anchor or prev.ukc_digest!=digest: raise ValueError("immutable correspondence")
            if prev.witness is witness:return prev
            if self._valid(prev):raise ValueError("current correspondence cannot be replaced")
        elif len(self._bindings)>=self.cap:raise ValueError("correspondence cap")
        result=Binding(ukc_id,digest,anchor,witness)
        self._bindings[ukc_id]=result
        return result
    @staticmethod
    def _axes(axes):
        if type(axes) is not tuple or len(axes)>64 or any(type(a) is not str or not a or len(a.encode("utf-8"))>256 for a in axes) or len(set(axes))!=len(axes):
            raise ValueError("bounded unique typed axes")
        return axes
    def query(self,scope,cues,target_role,*,categories=(),parameters=()):
        cats,pars=self._axes(categories),self._axes(parameters)
        answer=self.core.query(scope,tuple(cues),target_role)
        if answer.status!="observed":return TypedView(answer.status,answer)
        b=self._bindings.get(answer.identity)
        if not self._valid(b):return TypedView("typed_binding_unavailable",answer)
        # Separate provenance and uncertainty: never collapse conflicting
        # attribute evidence into a single inferred category or value.
        cat=tuple((a,self.atlas.category(self.owner,b.anchor,a))for a in cats)
        par=tuple((a,self.atlas.parameter(self.owner,b.anchor,a))for a in pars)
        return TypedView("observed_with_typed_view",answer,b,cat,par)
    def current(self,prior,scope,cues,target_role,*,categories=(),parameters=()):
        if type(prior) is not TypedView or prior.status!="observed_with_typed_view" or not self._valid(prior.binding):return False
        return self.query(scope,cues,target_role,categories=categories,parameters=parameters)==prior
