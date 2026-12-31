"""Experimental invariant candidate projection over a single ExperienceCore owner.

Attested numeric observations are not facts. The HKB must already contain
the independently admitted external packet. No new fact writer, no runtime
route, no invented numeric rank.
"""
from dataclasses import dataclass
from hashlib import sha256
from ..global_merge.experience_core import ExperienceCore, Experience
from ..hkb.body import _receipt
from ..hkb.contract import Observation
from ..hmce.vsa2_projector.invariant_atlas import InvariantAtlas, InvariantHit
from ..hmce.vsa2_projector.experience import Witness
from ..hmce.vsa2_projector.semantic_atlas import Refused


def _current(body, pin):
    current=body._active.get(pin[0])
    return current is not None and _receipt(current[0])==pin and body._atlas.current(body._owner,current[0])


@dataclass(frozen=True)
class InvariantBinding:
    atlas: InvariantAtlas
    pins: tuple=()
    def __post_init__(self):
        if type(self.atlas) is not InvariantAtlas or type(self.pins) is not tuple:
            raise ValueError("immutable binding")
        if any(type(p) is not tuple or len(p)!=5 for p in self.pins):
            raise ValueError("owner receipt required")
        records={s:g for s,g,_,_ in self.atlas.records}
        if len({p[3] for p in self.pins})!=len(self.pins) or {p[3]:p[2] for p in self.pins}!=records:
            raise ValueError("invariant evidence must map to exact receipt")
    def acquire(self, core, fit, cal, contrast, *, expected_owner, expected_atlas):
        if type(core) is not ExperienceCore or core.digest()!=expected_owner or self.atlas.digest()!=expected_atlas:
            raise Refused("stale owner or invariant")
        _,body=core.views()
        pins=list(self.pins);cohort=[]
        for part in (fit,cal,contrast):
            rows=[]
            for e in part:
                if type(e) is not Experience or e.sensor!=self.atlas.sensor:
                    raise Refused("matching observed sensor required")
                row=Observation.parse(e.packet,body.parameters)
                if row.context!=self.atlas.context or row.scope!=core._active()[3]:
                    raise Refused("wrong source scope/context")
                active=body._active.get(row.source)
                if active is None:
                    raise Refused("source not independently admitted")
                pin=_receipt(active[0])
                if pin[:4]!=(row.source,row.revision,row.group,sha256(e.packet).hexdigest()) or not _current(body,pin):
                    raise Refused("foreign or stale source receipt")
                rows.append(Witness(row.group,pin[3],e.sensor,row.context,e.point))
                pins.append(pin)
            cohort.append(tuple(rows))
        atlas=self.atlas.acquire(*cohort,expected_digest=expected_atlas)
        if core.digest()!=expected_owner:raise Refused("owner changed")
        return InvariantBinding(atlas,tuple(pins))
    def refresh(self,core,*,expected_owner):
        if type(core) is not ExperienceCore or core.digest()!=expected_owner:
            raise Refused("stale owner")
        _,body=core.views()
        atlas=self.atlas
        for pin in self.pins:
            if pin[3] not in atlas.revoked and not _current(body,pin):
                atlas=atlas.revoke(pin[3],expected_digest=atlas.digest())
        if core.digest()!=expected_owner:raise Refused("owner changed")
        return CurrentInvariant(atlas,expected_owner,core._active()[3])


@dataclass(frozen=True)
class CurrentInvariant:
    atlas: InvariantAtlas
    owner: str
    scope: str
    def read(self,core,point,scope,context,sensor):
        if core.digest()!=self.owner:
            return InvariantHit("stale_owner",None,(0,0,0))
        if self.scope!=scope:
            return InvariantHit("wrong_scope",None,(0,0,0))
        return self.atlas.read(point,context,sensor)
