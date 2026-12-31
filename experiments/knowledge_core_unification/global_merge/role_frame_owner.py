"""Lossless role chart owner snapshot; requalify from exact role observations."""
from dataclasses import dataclass,asdict,field
from hashlib import sha256
import json
from ..hmce.vsa2_projector.scope_knowledge import ScopeKnowledge
from .role_frame_chart import RoleObservation,RoleFrameChart,fit_role_chart

VERSION="role.frame.owner.v1"
def _dump(o):return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False)
def _sha(o):return sha256(_dump(o).encode()).hexdigest()

@dataclass(frozen=True)
class RoleFrameOwner:
    knowledge:ScopeKnowledge
    fit:tuple
    cal:tuple
    _chart:RoleFrameChart=field(init=False,repr=False,compare=False)
    _blob:str=field(init=False,repr=False,compare=False)
    _pin:str=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.knowledge) is not ScopeKnowledge or type(self.fit) is not tuple or type(self.cal) is not tuple:
            raise ValueError("immutable typed fit and calibration")
        chart=fit_role_chart(self.knowledge,self.fit,self.cal)
        p=dict(version=VERSION,knowledge=json.loads(self.knowledge.snapshot()),
               fit=[asdict(r) for r in self.fit],cal=[asdict(r) for r in self.cal],
               chart_pin=chart.digest(),qualified=chart.qualified)
        blob=_dump(dict(payload=p,sha256=_sha(p)))
        if len(blob)>64<<20:raise ValueError("bounded owner snapshot")
        object.__setattr__(self,"_chart",chart);object.__setattr__(self,"_blob",blob)
        object.__setattr__(self,"_pin",sha256(blob.encode()).hexdigest())
    @property
    def chart(self):return self._chart
    def snapshot(self):return self._blob
    def digest(self):return self._pin
    @classmethod
    def restore(cls,blob,*,expected_digest=None):
        if type(blob) is not str or len(blob)>64<<20:raise ValueError("bounded snapshot")
        if expected_digest is not None and (type(expected_digest) is not str or sha256(blob.encode()).hexdigest()!=expected_digest):
            raise ValueError("foreign snapshot")
        doc=json.loads(blob);p=doc["payload"]
        if p.get("version")!=VERSION or _sha(p)!=doc["sha256"]:raise ValueError("owner checksum")
        k=ScopeKnowledge.restore(_dump(p["knowledge"]))
        def evidence(rows):
            return tuple(RoleObservation(r["group"],r["source_sha"],r["scope"],r["actor"],tuple(tuple(x) for x in r["span"])) for r in rows)
        owner=cls(k,evidence(p["fit"]),evidence(p["cal"]))
        # Recomputed exact qualified roles and chart digest, not a stored
        # orientation table accepted because its surrounding hash matches.
        if owner.snapshot()!=_dump(doc):raise ValueError("noncanonical or unqualified role owner")
        return owner
