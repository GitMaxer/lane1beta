"""Read-only persistent invariant projection over an existing common owner."""
from dataclasses import dataclass
from hashlib import sha256
import json
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import Observation,encode
from ..hmce.vsa2_projector.invariant_atlas import InvariantAtlas
from ..purple_vsa2_witnessed_invariants_p115.bridge import InvariantBinding,CurrentInvariant

VERSION="purple.invariant-binding.v1"
LIMIT=32<<20


def _wire(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _prefix(journal,n):
    if type(n) is not int or not 0<=n<=len(journal):raise ValueError("source journal ancestry")
    h=sha256(b"purple.invariant-journal.v1")
    for op,raw in journal[:n]:
        data=raw if op=="write" else encode(raw)
        h.update(op.encode()+len(data).to_bytes(8,"big")+data)
    return h.hexdigest()


def _hash(s):
    if type(s) is not str or len(s)!=64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError("digest")
    return s


def _owner(core,expected):
    if type(core) is not ExperienceCore or core.digest()!=expected:raise ValueError("stale owner")
    # Private current cache, read only. Never return it to external API.
    _,body,_,scope,_=core._active()
    return body,scope


@dataclass(frozen=True)
class PersistentBinding:
    binding:InvariantBinding
    owner_namespace:str
    scope:str
    journal_count:int
    journal_prefix:str
    def __post_init__(self):
        if type(self.binding) is not InvariantBinding or type(self.owner_namespace) is not str or type(self.scope) is not str:
            raise ValueError("binding owner scope")
        if type(self.journal_count) is not int or not 0<=self.journal_count<=16384:
            raise ValueError("bounded source journal")
        _hash(self.journal_prefix)
    @classmethod
    def seal(cls,core,binding,*,expected_owner):
        body,scope=_owner(core,expected_owner)
        obj=cls(binding,body._owner.namespace,scope,len(body._journal),_prefix(body._journal,len(body._journal)))
        obj._validate(body,scope)
        if core.digest()!=expected_owner:raise ValueError("owner changed")
        return obj
    def _validate(self,body,scope):
        if (scope!=self.scope or body._owner.namespace!=self.owner_namespace
            or _prefix(body._journal,self.journal_count)!=self.journal_prefix):
            raise ValueError("foreign/divergent source journal")
        # Validate all declared receipt pins against verified owner history.
        # Full five-field receipt, not a caller-supplied packet hash alone.
        wanted=set(self.binding.pins);found=set()
        for e in body._atlas._history[:sum(op=="write" for op,_ in body._journal[:self.journal_count])]:
            pin=_receipt(e.pin)
            if pin not in wanted:continue
            row=Observation.parse(e.record.raw,body.parameters)
            if row.scope!=scope or row.context!=self.binding.atlas.context:
                raise ValueError("foreign invariant evidence scope")
            found.add(pin)
        if wanted!=found:raise ValueError("unwitnessed historical receipt")
    def payload(self):
        return dict(version=VERSION,namespace=self.owner_namespace,scope=self.scope,
                    journal_count=self.journal_count,journal_prefix=self.journal_prefix,
                    atlas=json.loads(self.binding.atlas.snapshot()),pins=self.binding.pins)
    def digest(self):return sha256(_wire(self.payload())).hexdigest()
    def snapshot(self):
        out=_wire(dict(payload=self.payload(),sha256=self.digest()))
        if len(out)>LIMIT:raise ValueError("binding snapshot budget")
        return out
    @classmethod
    def restore(cls,blob,core,*,expected_owner):
        if type(blob) is not bytes or len(blob)>LIMIT:raise ValueError("bounded snapshot")
        doc=json.loads(blob);p=doc["payload"]
        if set(doc)!={"payload","sha256"} or set(p)!={"version","namespace","scope","journal_count","journal_prefix","atlas","pins"} or p["version"]!=VERSION:
            raise ValueError("binding schema")
        atlas=InvariantAtlas.restore(_wire(p["atlas"]).decode())
        b=InvariantBinding(atlas,tuple(tuple(x) for x in p["pins"]))
        obj=cls(b,p["namespace"],p["scope"],p["journal_count"],p["journal_prefix"])
        if obj.snapshot()!=blob:raise ValueError("noncanonical/checksum binding")
        body,scope=_owner(core,expected_owner);obj._validate(body,scope)
        if core.digest()!=expected_owner:raise ValueError("owner changed")
        return obj
    def refresh(self,core,*,expected_owner):
        body,scope=_owner(core,expected_owner);self._validate(body,scope)
        active={_receipt(p) for p,_ in body._active.values() if body._atlas.current(body._owner,p)}
        a=self.binding.atlas
        revoked=tuple(sorted(set(a.revoked)|{p[3] for p in self.binding.pins if p not in active}))
        if revoked!=a.revoked:
            a=InvariantAtlas(a.namespace,a.context,a.sensor,a.minimum,a.cells,a.records,revoked)
        if core.digest()!=expected_owner:raise ValueError("owner changed")
        return CurrentInvariant(a,expected_owner,scope)
