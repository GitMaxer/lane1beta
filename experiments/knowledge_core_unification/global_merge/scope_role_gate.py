"""Concordance gate: inferred scope can support, never create, source authority."""
from dataclasses import dataclass,field
from hashlib import sha256
import json
from ..hmce.vsa2_projector.scope_knowledge import ScopeKnowledge
from ..hmce.vsa2_projector.scope_contrast import span
from ..hmce.vsa2_projector.scoped_orientation_bank import OrientationBank,ContextReceipt
from ..hmce.vsa2_residual.scoped_role_bridge import ScopedRoleInput,route_scoped
from ..hmce.vsa2_residual.role_block_bridge import pin_string

@dataclass(frozen=True)
class ScopeRoleFrame:
    status:str
    scope_pin:str
    bank_pin:str
    source_sha:str
    inferred_context:str|None
    observed_context:str|None
    orientation:ScopedRoleInput|None
    execution_permitted:bool=False
    def __post_init__(self):
        if self.execution_permitted is not False:raise ValueError("candidate-only")
    @property
    def witnessed(self):return None

@dataclass(frozen=True)
class ScopeRoleGate:
    knowledge:ScopeKnowledge
    bank:OrientationBank
    # Declared schema alias only; inference does not pick or mutate mappings.
    context_map:tuple
    _scope_pin:str=field(init=False,repr=False)
    _bank_pin:str=field(init=False,repr=False)
    _pin:str=field(init=False,repr=False)
    def __post_init__(self):
        if type(self.knowledge) is not ScopeKnowledge or type(self.bank) is not OrientationBank:
            raise ValueError("explicit immutable knowledge and orientation bank")
        if type(self.context_map) is not tuple or not 1<=len(self.context_map)<=64 or any(type(r) is not tuple or len(r)!=2 or any(type(x) is not str or not x for x in r) for r in self.context_map):
            raise ValueError("explicit scope schema aliases")
        if self.context_map!=tuple(sorted(set(self.context_map))) or any(len({r[i] for r in self.context_map})!=len(self.context_map) for i in (0,1)):
            raise ValueError("canonical one-to-one scope aliases")
        if not set(b for a,b in self.context_map)<=set(e.context for e in self.bank.entries):
            raise ValueError("unqualified orientation context")
        s,b=self.knowledge.digest(),self.bank.digest()
        object.__setattr__(self,"_scope_pin",s);object.__setattr__(self,"_bank_pin",b)
        object.__setattr__(self,"_pin",sha256(json.dumps(("scope-role-gate.v1",s,b,self.context_map),separators=(",",":")).encode()).hexdigest())
    def digest(self):return self._pin
    def read(self,tokens,spans,receipt,*,expected_gate_pin,expected_source_sha,expected_model_pin):
        p=pin_string(expected_gate_pin);source=pin_string(expected_source_sha)
        def finish(status,q=None,o=None,r=None):
            return ScopeRoleFrame(status,self._scope_pin,self._bank_pin,source,q,o,r)
        if p!=self._pin:return finish("stale_gate")
        if type(receipt) is not ContextReceipt or receipt.origin!="observed" or receipt.source_sha!=source:
            return finish("independent_context_required")
        q=self.knowledge.read(span(tokens,spans))
        if q.context is None:return finish("scope_unknown",None,receipt.context)
        target=dict(self.context_map).get(q.context)
        if target!=receipt.context:return finish("scope_disagreement",q.context,receipt.context)
        r=route_scoped(self.bank,receipt,tokens,spans,expected_bank_pin=self._bank_pin,
                       expected_context=target,expected_source_sha=source,expected_model_pin=expected_model_pin)
        return finish(r.status,q.context,receipt.context,r)
