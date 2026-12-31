"""Detached single-publication A/B experience owner (not native plasticity).

One external HKB observation and one declared sensor view are submitted as an
experience. The existing HKB Atlas owns facts. VASA acquires geometry only
from canonical current HKB source receipts, never a self-produced prediction.
Both candidate catalog and fact journal are staged off-owner; publish once.
This cold reference deliberately spends full journal replay, unlike M01's
hot single-writer page refresh. No real-world source authentication claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import zlib

from ..hkb.body import KnowledgeBody, _receipt, _id
from ..hkb.contract import Observation, Query, decode, encode, require, MAX_READ_BYTES
from ..hkb.joint import joint_read
from ..hkb.alternatives import VERSION as ALTERNATIVES, _parse
from ..hkb.superposition import Memory
from ..hmce.vsa2_projector.experience import Witness, DiscoveryPolicy
from ..hmce.vsa2_projector.semantic_atlas import _sha, _vec, _dump
from ..hmce.vsa2_projector.source_acquisition import SourceQualifiedAcquisition
from ..global_merge.unified_read import read as unified_read
from .correlated_trajectory import read as correlated_read

VERSION="orange.experience-owner.v2"
LIMIT=64<<20


@dataclass(frozen=True)
class Experience:
    packet: bytes
    sensor: str
    view64: tuple

    def __post_init__(self):
        require(type(self.packet) is bytes and type(self.sensor) is str
                and 0 < len(self.sensor) <= 256, "external experience envelope")
        object.__setattr__(self,"view64",_vec(self.view64))


@dataclass(frozen=True)
class Read:
    owner_digest: str
    status: str
    facts: bytes
    unified: bytes | None
    execution_permitted: bool=False


def _payload(location,sensor,body,a,pins,width,seed):
    return dict(version=VERSION,location=location,sensor=sensor,
                journal=json.loads(body.dumps()),acquisition=json.loads(a.snapshot()),
                pins=sorted(pins),width=width,seed=seed)


def _seal(location,sensor,body,a,pins,width,seed):
    raw=encode(_payload(location,sensor,body,a,pins,width,seed))
    require(len(raw)<=LIMIT,"joint archive byte budget")
    return b"AB02"+sha256(raw).digest()+zlib.compress(raw,3)


def _open(blob):
    require(type(blob) is bytes and 36<len(blob)<=LIMIT+65536 and blob[:4]==b"AB02",
            "bounded joint archive required")
    d=zlib.decompressobj()
    try:
        raw=d.decompress(blob[36:],LIMIT+1)
    except zlib.error as exc:
        raise ValueError("invalid joint archive compression") from exc
    require(d.eof and not d.unused_data and not d.unconsumed_tail
            and len(raw)<=LIMIT and sha256(raw).digest()==blob[4:36],
            "experience owner content integrity")
    p=decode(raw,LIMIT)
    require(p["version"]==VERSION,"joint archive version")
    body=KnowledgeBody.loads(encode(p["journal"]))
    a=SourceQualifiedAcquisition.restore(_dump(p["acquisition"]))
    pins=tuple((tuple(row[0]),row[1]) for row in p["pins"])
    # All committed VASA source fingerprints must resolve to the one B
    # authority's historical pins. The live status is checked separately.
    registry={tuple(row) for row in json.loads(a.snapshot())["payload"]["source_groups"]}
    require(registry=={(pin[3],_sha(pin[2])) for pin,_ in pins}
            and len(registry)==len(pins),"A/B source manifest mismatch")
    historical={_receipt(entry.pin) for entry in body._atlas._history}
    for pin,envelope in pins:
        require(type(envelope) is str and len(envelope)==64
                and all(c in "0123456789abcdef" for c in envelope),
                "invalid experience envelope hash")
        require(pin in historical,"A source never witnessed in B")
    require(raw==encode(_payload(tuple(p["location"]),p["sensor"],body,a,pins,p["width"],p["seed"])),
            "noncanonical experience owner")
    return tuple(p["location"]),p["sensor"],body,a,pins,p["width"],p["seed"]


def _current(body,pins):
    return all(pin[0] in body._active and _receipt(body._active[pin[0]][0])==pin
               for pin,_ in pins)


class Owner:
    """Atomic paired state via immutable canonical bytes; one local writer."""
    def __init__(self,body,location,sensor,*,width=256,seed=9413):
        require(type(body) is KnowledgeBody and type(location) is tuple
                and len(location)==3 and type(sensor) is str and sensor,
                "HKB owner and explicit sensor scope")
        require(width in (256,512) and type(seed) is int and 0<=seed<2**32,"M basis")
        scope,context,time=location
        # Reuse actual HKB typed query contract for scope.
        from ..hkb.contract import name,integer
        name(scope);name(context);integer(time);name(sensor)
        a=SourceQualifiedAcquisition(body._owner.namespace+"-geometry")
        self._blob=_seal(location,sensor,body,a,(),width,seed)

    def digest(self):return sha256(self._blob).hexdigest()
    def snapshot(self):return self._blob

    @classmethod
    def restore(cls,blob):
        loc,sensor,b,a,pins,width,seed=_open(blob)
        obj=cls(b,loc,sensor,width=width,seed=seed)
        obj._blob=blob
        return obj

    def _draft(self,expected):
        require(self.digest()==expected,"stale experience owner")
        return _open(self._blob)

    def _publish(self,expected,loc,sensor,b,a,pins,width,seed):
        candidate=_seal(loc,sensor,b,a,pins,width,seed)
        require(len(candidate)<=LIMIT+65536,"joint snapshot budget")
        _open(candidate)
        require(self.digest()==expected,"stale experience owner publication")
        self._blob=candidate

    def acquire(self,fit,cal,contrast,*,protect=(),operation="discover",
                policy=DiscoveryPolicy(),expected_digest):
        loc,sensor,b,a,pins,width,seed=self._draft(expected_digest)
        require(_current(b,pins),"stale geometry witnesses; requalification required")
        parts=(fit,cal,contrast,protect)
        require(all(type(p) in (tuple,list) for p in parts)
                and sum(map(len,parts))<=policy.max_rows,"bounded experience batches")
        seen_sources=set();events={};new_pins=[];witnesses=[]
        used_rows=[b._active[pin[0]][1] for pin,_ in pins]
        used_events={_id(row.scope,row.event) for row in used_rows}
        used_subjects={row.left for row in used_rows}
        for i,part in enumerate(parts):
            ws=[]
            for e in part:
                require(type(e) is Experience and e.sensor==sensor,"scope matched experience")
                o=Observation.parse(e.packet,b.parameters)
                require((o.scope,o.context,o.time)==loc and o.revision==0
                        and o.right==sensor,
                        "new source in exact sensor scope/anchor required")
                # Prevent a same event or identity from crossing geometry
                # fit/calibration/contrast/protect partitions.
                key=_id(o.scope,o.event)
                require(key not in used_events and o.left not in used_subjects,
                        "previously acquired geometry event/subject; explicit requalification required")
                require(events.setdefault(("event",key),i)==i
                        and events.setdefault(("subject",o.left),i)==i,
                        "experience event/subject overlap across partitions")
                require(o.source not in seen_sources and o.source not in b._active,
                        "duplicate or preexisting experience source")
                seen_sources.add(o.source)
                ch=b.write(e.packet)
                require(ch.operation=="write","expected current external observation")
                pin=ch.receipt
                require(pin[3]==sha256(encode(decode(e.packet))).hexdigest(),
                        "receipt does not bind canonical HKB observation")
                # Point is a declared independent sensory measurement in this
                # envelope, not derived from factual target or prediction.
                env=sha256(encode([pin,e.sensor,e.view64])).hexdigest()
                new_pins.append((pin,env))
                ws.append(Witness(o.group,pin[3],sensor,loc[1],e.view64))
            witnesses.append(tuple(ws))
        before=a.digest()
        r=a.apply(operation,loc[1],sensor,*witnesses[:3],protect=witnesses[3],
                  policy=policy,expected_digest=before)
        if a.digest()!=before:pins=pins+tuple(new_pins)
        # A may refuse new geometry without invalidating registered B facts.
        # Hard input/authority errors raise before publication of either.
        self._publish(expected_digest,loc,sensor,b,a,pins,width,seed)
        return dict(owner=self.digest(),geometry_changed=a.digest()!=before,
                    facts_registered=len(new_pins),geometry=r)

    def observe(self,packet,*,expected_prior=None,expected_digest):
        loc,sensor,b,a,pins,width,seed=self._draft(expected_digest)
        ch=b.write(packet,expected_prior=expected_prior)
        self._publish(expected_digest,loc,sensor,b,a,pins,width,seed)
        return ch

    def revoke(self,receipt,*,expected_digest):
        loc,sensor,b,a,pins,width,seed=self._draft(expected_digest)
        ch=b.revoke(receipt)
        self._publish(expected_digest,loc,sensor,b,a,pins,width,seed)
        return ch

    def prepare(self):
        """Materialize one independent, generation-bound reader."""
        expected=self.digest()
        loc,sensor,b,a,pins,width,seed=_open(self._blob)
        qualified=_current(b,pins)
        m=Memory.acquire(b,tuple(sorted(b.roles)),width=width,seed=seed) if qualified else None
        catalog=a.view() if qualified else None
        require(self.digest()==expected,"owner changed during preparation")
        return Prepared(self,expected,loc,b,b._atlas.epoch,sha256(b.dumps()).hexdigest(),
                        m,catalog,catalog.digest() if catalog is not None else None)

    def read(self,program,packet,view64,path):
        return self.prepare().read(program,packet,view64,path)

    def current(self,program,packet,view64,path,result):
        return (type(result) is Read and result.owner_digest==self.digest()
                and result==self.read(program,packet,view64,path))


@dataclass(frozen=True)
class Prepared:
    """Reusable detached reader. No live owner mutations; stale use refused."""
    owner: Owner
    generation: str
    location: tuple
    _body: KnowledgeBody
    _epoch: int
    _journal_digest: str
    _memory: Memory | None
    _catalog: object
    _catalog_digest: str | None

    def _check(self):
        require(self.owner.digest()==self.generation,"stale prepared owner")
        require(self._body._atlas.epoch==self._epoch
                and sha256(self._body.dumps()).hexdigest()==self._journal_digest,
                "changed prepared source state")
        require((self._memory is None and self._catalog is None and self._catalog_digest is None)
                or (type(self._memory) is Memory and self._memory.owner is self._body
                    and self._memory.current() and self._memory.content_current()
                    and self._catalog is not None and self._catalog.digest()==self._catalog_digest),
                "changed prepared geometry")

    def read(self,program,packet,view64,path):
        self._check()
        alternatives=decode(packet).get("version")==ALTERNATIVES
        if alternatives:
            choices=_parse(packet)
            q=Query.parse(choices[min(choices)][2])
        else:
            q=Query.parse(packet)
        status="stale_geometry" if self._memory is None else "outside_geometry_scope"
        result=None
        if self._memory is not None and (q.scope,q.context,q.time)==self.location:
            runner=correlated_read if alternatives else unified_read
            f=runner(self._memory,program,packet,self._catalog,view64,path)
            status=f.status;result=f.wire()
            # Both existing readers' navigation envelopes contain the exact
            # fresh joint read; avoid recomputing it only to serialize it again.
            facts=encode(decode(f.navigation, MAX_READ_BYTES)["read"])
        else:
            facts=joint_read(self._body,packet).wire()
        self._check()
        return Read(self.generation,status,facts,result)
