"""Source-grounded read authority for the opt-in resonance experiment.

This is not a text-to-address resolver. The experimental caller must supply
an explicit directed HKB address; current owner, generation, slot and source
proof are independently rechecked. A factual read does not authorize learning.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.contract import encode
if __package__:
    from .resonant import Packet
else:
    from resonant import Packet

@dataclass(frozen=True)
class QualifiedPacket:
    owner: str
    generation: str
    epoch: int
    width: int
    binding_seed: int
    address: tuple
    pins: tuple
    field_mask: int
    packet: Packet

    @classmethod
    def issue(cls,memory,key):
        if type(memory) is not Memory:raise ValueError('actual HKB Memory required')
        if type(key) is not tuple or len(key)!=7:raise ValueError('explicit directed HKB address')
        if not memory.current() or not memory.content_current():raise ValueError('stale/interfered HKB memory')
        facts=factual(memory.owner,_probe(key));status,field=memory.recover(key)
        if facts.evidence.status!='observed' or facts.conflict_mask or status!='recovered' or not facts.evidence.pins or not facts.paired.rows:
            raise ValueError('source evidence not uniquely observed')
        pins=tuple(facts.evidence.pins);proof=sha256(encode(pins)).hexdigest()
        slots=[s for p in memory.pages for s in p.slots if s.key==key]
        if len(slots)!=1 or slots[0].proof!=proof or slots[0].mask!=field.mask or field.mask!=facts.paired.mask:
            raise ValueError('source proof/support mismatch')
        if np.max(abs(values(field)-values(facts.paired)))>=1e-8:
            raise ValueError('recovered field differs from factual support')
        packet=Packet.from_field(field,proof)
        return cls(memory.owner._owner.namespace,memory.generation,memory.epoch,memory.width,memory.seed,key,pins,field.mask,packet)

    def validate(self,memory):
        if type(self) is not QualifiedPacket:raise ValueError('qualified packet required')
        if self!=QualifiedPacket.issue(memory,self.address):raise ValueError('altered source/owner/generation/field')
        return self.packet
