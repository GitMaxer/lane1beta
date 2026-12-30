"""Read-only coupling to upstream typed_view, no inferred category registration.

Requires exact upstream implementation loaded by caller. Only a separate
external atlas witness of the complete packet bytes can bind the proposal
to a current observed UKC occurrence. The proposal never witnesses truth.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from multimodal import Packet,TypingCore,Receipt

def packet_bytes(packet):
    if type(packet) is not Packet:raise TypeError("packet")
    packet.validate()
    return json.dumps(["hmce2:packet:v2",packet.scope,packet.occurrence,[(v.kind,v.payload) for v in packet.views]],
                      sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()

@dataclass(frozen=True)
class Combined:
    status:str
    ukc_view:object
    source_pin:object=None
    proposal:Receipt|None=None
    authority:bool=False
    execution_permitted:bool=False

class ProposalView:
    def __init__(self,typing,view):
        if type(typing) is not TypingCore:
            raise TypeError("exact typing core")
        # No fallback to a duck-typed witness authority.
        from typed_view import TypedKnowledgeView
        if type(view) is not TypedKnowledgeView:raise TypeError("exact upstream read-only view")
        self.typing,self.view=typing,view
    def read(self,packet,source_pin,scope,cues,target_role,*,categories=(),parameters=()):
        from typed_atlas import Pin
        v=self.view.query(scope,cues,target_role,categories=categories,parameters=parameters)
        def refused(reason):return Combined(reason,v)
        if v.status!="observed_with_typed_view":return refused(v.status)
        if type(packet) is not Packet or packet.scope!=scope or packet.occurrence not in v.ukc_answer.occurrences:
            return refused("unbound_occurrence")
        a,o=self.view.atlas,self.view.owner
        try:
            if type(source_pin) is not Pin or not a.current(o,source_pin):
                return refused("stale_or_foreign_source")
            if source_pin.raw_sha!=sha256(packet_bytes(packet)).hexdigest():
                return refused("packet_bytes_mismatch")
            if not any(e.pin is source_pin for e in a.identity_evidence(o,v.binding.anchor)):
                return refused("identity_packet_unbound")
        except (ValueError,KeyError):return refused("invalid_source")
        p=self.typing.predict(packet)
        if p.authority or p.execution_permitted:raise RuntimeError("proposal cannot witness")
        # Existing categorical/parameter evidence and a newly predicted label
        # are returned side by side, never merged or fed into UKC's authority.
        return Combined("observed_with_candidate_typing",v,source_pin,p)
    def current(self,r,packet,source_pin,scope,cues,target_role,*,categories=(),parameters=()):
        return type(r) is Combined and r.status=="observed_with_candidate_typing" and r==self.read(packet,source_pin,scope,cues,target_role,categories=categories,parameters=parameters)
