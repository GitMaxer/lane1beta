"""Detached common experience owner: adaptive charts and HKB fact/trajectory state.

The source packet is the canonical HKB observation, and the 64D observation is
a caller-attested view of that same experience. No claim that matching a digest
authenticates the source or that this view was produced by a live organism.
One immutable single-writer generation, no duplicated factual authority.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,field
from hashlib import sha256
import json

from ..hkb.body import KnowledgeBody, _receipt
from ..hkb.contract import Observation, decode, encode, require, name, MAX_READ_BYTES
from ..hkb.navigation_frame import _navigate_pinned, candidate_tree
from ..hkb.superposition import Memory
from ..hkb.revision_refresh import RevisionMemory
from ..hkb.content_search import Search, search as search_memory
from ..hkb.adaptive import AdaptiveIndex
from ..hkb.content_bound import bounded_search
from ..hkb.content_scalar import SearchGeometry
from ..hkb.sealed_read import SealedMemory
from ..hkb.lattice import Field
from ..hkb.trajectory import Program
from ..hmce.vsa2_projector.experience import Witness, DiscoveryPolicy
from ..hmce.vsa2_projector.semantic_atlas import Policy, Ref, _sha, _vec
from ..hmce.vsa2_projector.source_acquisition import SourceQualifiedAcquisition
from .unified_read import UnifiedFrame, _finish_pinned

VERSION="ukc.experience-core.v1"
LIMIT=64 << 20


@dataclass(frozen=True)
class Experience:
    """One external event packet plus an explicitly observed 64D sensor view."""
    packet: bytes
    sensor: str
    point: tuple
    origin: str = "observed"

    def __post_init__(self):
        require(type(self.packet) is bytes and encode(decode(self.packet))==self.packet,
                "canonical external event packet")
        require(type(self.sensor) is str and 0<len(self.sensor)<=256 and self.origin=="observed",
                "observed source and sensor required")
        object.__setattr__(self,"point",_vec(self.point))


def _seal(acquisition, body, bindings, scope):
    payload=dict(version=VERSION,scope=name(scope),atlas=json.loads(acquisition.snapshot()),
                 hkb=decode(body.dumps(),16<<20),
                 bindings=[[g,list(p)] for g,p in sorted(bindings.items())])
    raw=encode(payload)
    blob=encode(dict(payload=payload,sha256=sha256(raw).hexdigest()))
    require(len(blob)<=LIMIT,"common experience owner budget")
    return blob


def _open(blob):
    doc=decode(blob,LIMIT)
    require(type(doc) is dict and set(doc)=={"payload","sha256"},"owner envelope")
    d=doc["payload"]
    require(type(d) is dict and set(d)=={"version","scope","atlas","hkb","bindings"}
            and d["version"]==VERSION and sha256(encode(d)).hexdigest()==doc["sha256"],
            "owner version/checksum")
    scope=name(d["scope"])
    a=SourceQualifiedAcquisition.restore(json.dumps(d["atlas"],sort_keys=True,separators=(",",":"),allow_nan=False))
    b=KnowledgeBody.loads(encode(d["hkb"]))
    bindings={}
    # Reconstruct a compact historical source identity/revision/group/raw pin
    # index from Atlas's own journal, not from caller-provided geometry values.
    history={(r["source"],r["revision"],r["group"],sha256(encode(r)).hexdigest())
             for op,r in d["hkb"]["actions"] if op=="write"}
    for row in d["bindings"]:
        require(type(row) is list and len(row)==2 and type(row[1]) is list and len(row[1])==5,
                "source binding")
        g,p=row[0],tuple(row[1])
        require(g not in bindings and g==_sha(p[2]) and p[:4] in history,
                "source binding not present in the HKB journal")
        bindings[g]=p
    # Every committed acquisition group must have a historical HKB witness.
    pins=d["atlas"]["payload"]["source_groups"]
    require({g for s,g in pins}==set(bindings) and
            all(bindings[g][3]==s for s,g in pins),"unbound geometry source")
    require(_seal(a,b,bindings,scope)==blob,"noncanonical common experience state")
    return a,b,bindings,scope


def _admit(body,row,packet,writer=None):
    # Atlas exact replay is explicitly CAS'd at the *current* revision;
    # normal new/revision writes use the preceding revision.
    active=body._active.get(row.source)
    exact_replay=(active is not None and active[0].revision==row.revision and
                  _receipt(active[0])[3]==sha256(packet).hexdigest())
    expected=row.revision if exact_replay else row.revision-1 if row.revision else None
    return (body if writer is None else writer).write(packet,expected_prior=expected)


@dataclass(frozen=True)
class CandidateFrame:
    generation: str
    atlas: str
    navigation: bytes
    status: str
    search: Search | None
    execution_permitted: bool=field(default=False,init=False)

    def wire(self):
        require(self.search is None or (type(self.search) is Search and self.search.execution_permitted is False),"candidate search cannot grant execution authority")
        raw=encode(dict(version="ukc.experience-search.v1",generation=self.generation,
                           atlas=self.atlas,navigation=candidate_tree(decode(self.navigation, MAX_READ_BYTES)),status=self.status,
                           search=None if self.search is None else asdict(self.search),
                           authority="candidate_only",execution_permitted=False))
        require(len(raw)<=MAX_READ_BYTES,"generated candidate frame budget")
        return raw


def _current_chart(catalog,body,bindings,row):
    ref=Ref(row["space_id"],row["geometry_version"])
    chart=catalog.chart(ref)
    for g in chart.groups:
        p=bindings[g]
        active=body._active.get(p[0])
        if active is None or _receipt(active[0])!=p or not body._atlas.current(body._owner,active[0]):
            return False
    return True


class ExperienceCore:
    """Atomic opt-in ownership; current/archived geometry remains distinct from facts."""
    def __init__(self,body,namespace,*,scope,policy=Policy(),max_sources=8192):
        require(type(body) is KnowledgeBody,"explicit HKB owner")
        a=SourceQualifiedAcquisition(namespace,catalog_policy=policy,max_sources=max_sources)
        self._blob=_seal(a,body,{},scope)
        self._cache=None
        self._memory={}
        self._seals={}
        self._geometry={}
        self._indexes={}
        self._trackers={}
        self._prior_seals={}
        self._prior_geometry={}
        self._prior_indexes={}

    @classmethod
    def restore(cls,blob):
        _open(blob)
        owner=cls.__new__(cls)
        owner._blob=blob
        owner._cache=None
        owner._memory={}
        owner._seals={}
        owner._geometry={}
        owner._indexes={}
        owner._trackers={}
        owner._prior_seals={}
        owner._prior_geometry={}
        owner._prior_indexes={}
        return owner

    def snapshot(self):
        return self._blob

    def digest(self):
        return sha256(self._blob).hexdigest()

    def views(self):
        """Independent copies. Cannot mutate the published owner."""
        a,b,_,_=_open(self._blob)
        return a.view(),b

    def _active(self):
        if self._cache is None:
            a,b,bindings,scope=_open(self._blob)
            catalog=a.view()
            # This derived Catalog is private, not returned by views(), and
            # never mutated; only a new atomic snapshot can replace it.
            self._cache=(catalog,b,bindings,scope,catalog.digest())
        return self._cache

    def _commit(self,expected,a,b,bindings,scope,trackers=None):
        require(self.digest()==expected,"stale experience owner")
        blob=_seal(a,b,bindings,scope)
        validated_a,validated_b,validated_bindings,validated_scope=_open(blob)
        require(self.digest()==expected,"stale publication")
        if blob!=self._blob:
            # Reuse the validated, private restored generation. No redundant
            # journal replay on first read after publication. All old read
            # plans/derived pages are discarded.
            catalog=validated_a.view()
            # A tracker owns the independently cloned staged B, validated above
            # through exact journal replay. Keep that owner private so its
            # unchanged page objects, and only its exact changed-key receipts,
            # can cross the new generation.
            cache_body=b if trackers else validated_b
            if trackers:
                require(b.dumps()==validated_b.dumps() and
                        all(t.body is b for t in trackers.values()),"tracked owner mismatch")
            cache=(catalog,cache_body,validated_bindings,validated_scope,catalog.digest())
            self._blob=blob
            self._cache=cache
            self._memory={}
            self._prior_seals={k:v for k,v in self._seals.items() if trackers and k in trackers}
            self._prior_geometry={k:v for k,v in self._geometry.items() if trackers and k in trackers}
            self._prior_indexes={k:v for k,v in self._indexes.items() if trackers and k in trackers}
            self._seals={}
            self._geometry={}
            self._indexes={}
            self._trackers=trackers or {}
        return self.digest()

    def acquire(self,context,sensor,fit,cal,contrast,*,protect=(),
                operation="discover",policy=DiscoveryPolicy(),expected_digest,ref=None):
        """Stage both lanes; qualified facts can publish even if geometry is a no-op.

        A rejected/invalid transaction never mutates the owner. Geometry consumes
        a source only upon a successful geometry change. Same packet cannot add
        independent evidence by changing labels, group, or the sensor point.
        """
        require(self.digest()==expected_digest,"stale experience owner")
        parts=(fit,cal,contrast,protect)
        require(all(type(x) in (tuple,list) for x in parts) and
                0<sum(map(len,parts))<=policy.max_rows,"bounded experience cohort")
        a,b,bindings,scope=_open(self._blob)
        groups=set();sources=set();pins={};witnesses=[]
        writes=0
        for part in parts:
            rows=[]
            for e in part:
                require(type(e) is Experience and e.sensor==sensor and e.origin=="observed",
                        "observed matching sensor required")
                row=Observation.parse(e.packet,b.parameters)
                require(row.scope==scope and row.context==context and row.source not in sources and row.group not in groups,
                        "same context and independent sources/groups required")
                sources.add(row.source);groups.add(row.group)
                change=_admit(b,row,e.packet)
                require(change.operation in ("write","replay"),"source not admitted")
                pin=change.receipt
                require(pin[:3]==(row.source,row.revision,row.group)
                        and pin[3]==sha256(e.packet).hexdigest(),"source/geometry pin mismatch")
                pins[_sha(row.group)]=pin
                rows.append(Witness(row.group,pin[3],sensor,context,e.point))
                writes+=change.operation=="write"
            witnesses.append(tuple(rows))
        prior=a.digest()
        report=a.apply(operation,context,sensor,*witnesses[:3],protect=witnesses[3],
                       policy=policy,expected_digest=prior,ref=ref)
        changed=a.digest()!=prior
        if changed:
            bindings.update(pins)
        after=self._commit(expected_digest,a,b,bindings,scope)
        return dict(owner_before=expected_digest,owner_after=after,fact_writes=writes,
                    geometry_changed=changed,geometry=report,
                    status="joint_acquired" if changed else "fact_only" if writes else "no_change")

    def revise(self,packets=(),revocations=(),*,expected_digest):
        """HKB corrections are independent of chart learning. Old chart pins stay archived."""
        require(self.digest()==expected_digest,"stale experience owner")
        require(type(packets) is tuple and type(revocations) is tuple and
                0<len(packets)+len(revocations)<=256,"bounded correction batch")
        a,b,bindings,scope=_open(self._blob)
        # Only warm, already validated memory layouts are eligible. Building a
        # tracker is opt-in internal reuse; unobserved layouts take full acquire.
        trackers={k:RevisionMemory.fork_same_generation(m,b) for k,m in self._memory.items()}
        primary=next(iter(trackers.values()),None)
        changes=[]
        for packet in packets:
            require(type(packet) is bytes and encode(decode(packet))==packet,"canonical event")
            row=Observation.parse(packet,b.parameters)
            changes.append(_admit(b,row,packet,primary))
        for pin in revocations:
            changes.append((b if primary is None else primary).revoke(pin))
        for tracker in trackers.values():
            if tracker is not primary:tracker.share_tracking_from(primary)
        self._commit(expected_digest,a,b,bindings,scope,trackers)
        return tuple(changes)

    def _read_memory(self,body,key):
        if key not in self._memory:
            tracker=self._trackers.pop(key,None)
            if tracker is not None and tracker.body is body:
                self._memory[key]=tracker.refresh().memory
            else:
                predicates,width,seed=key
                self._memory[key]=Memory.acquire(body,predicates,width=width,seed=seed)
        return self._memory[key]

    def read(self,packet,view64,program,path,*,predicates=("sense",),width=256,seed=9413,proposal=None):
        """Route and read a single immutable generation; stale chart sources block trajectory.

        Observer facts can still be returned when a chart is stale or unknown. A
        cached read owner/Memory is private derived state; revisions invalidate it.
        """
        require(type(program) is Program,"frozen relation program")
        generation=self.digest()
        catalog,body,bindings,scope,atlas_pin=self._active()
        key=(predicates,width,seed)
        memory=self._read_memory(body,key)
        nav=_navigate_pinned(body,packet,catalog,view64,atlas_pin,proposal=proposal)
        route=decode(nav.route,MAX_READ_BYTES)["semantic_spaces"]
        if decode(packet)["scope"]!=scope:
            f=UnifiedFrame(sha256(packet).hexdigest(),atlas_pin,memory.generation,program.digest,
                           "wrong_scope_navigation",nav.wire(),None)
        elif route["status"]=="routed":
            row=route["active"][0]
            if not _current_chart(catalog,body,bindings,row):
                f=UnifiedFrame(sha256(packet).hexdigest(),atlas_pin,memory.generation,program.digest,
                               "stale_navigation",nav.wire(),None)
            else:
                f=_finish_pinned(memory,program,packet,path,nav,atlas_pin)
        else:
            f=_finish_pinned(memory,program,packet,path,nav,atlas_pin)
        require(generation==self.digest(),"experience generation changed during read")
        return f


    def read_alternatives(self,packet,view64,program,path,**options):
        """Explicit correlated candidate read on the same immutable owner."""
        from .joint_knowledge import read
        return read(self,packet,view64,program,path,**options)

    def search(self,location,predicate,from_role,to_role,cue,view64,*,predicates=("sense",),
               width=256,seed=9413,proposal=None,sealed=False,geometry_bound=False,adaptive_bound=False,**bounds):
        """Content-addressed candidate retrieval, no entity identity in the request.

        A current adaptive chart qualifies the region; the actual current HKB
        distributed pages supply candidate scores. The result cannot create a
        fact or supply a grounded orientation to the factual reader. With
        sealed=True, adaptive_bound opts into one pruning byte per active
        facet. This derived state never enters the shared journal.
        """
        from ..hmce.vsa2_projector.bridge import adaptive_navigation
        require(type(cue) is Field and type(sealed) is bool and type(geometry_bound) is bool
                and type(adaptive_bound) is bool and (sealed or not (geometry_bound or adaptive_bound)),"externally observed typed cue/read mode")
        generation=self.digest()
        catalog,body,bindings,scope,atlas_pin=self._active()
        key=(predicates,width,seed)
        memory=self._read_memory(body,key)
        route=adaptive_navigation(catalog,view64,location[1],proposal=proposal)
        a=route["semantic_spaces"]
        status=a["status"];result=None
        if location[0]!=scope:
            status="wrong_scope_navigation"
        elif status=="routed":
            if not _current_chart(catalog,body,bindings,a["active"][0]):
                status="stale_navigation"
            else:
                if sealed:
                    # Opt-in and amortized over a private immutable generation.
                    if key not in self._seals:
                        prior=self._prior_seals.pop(key,None)
                        self._seals[key]=SealedMemory(memory) if prior is None else prior.reseal_copy(memory)
                    if geometry_bound and key not in self._geometry:
                        prior=self._prior_geometry.pop(key,None)
                        seal=self._seals[key]
                        self._geometry[key]=SearchGeometry(seal) if prior is None else prior.reseal_copy(seal)
                    if adaptive_bound and key not in self._indexes:
                        prior=self._prior_indexes.pop(key,None)
                        seal=self._seals[key]
                        self._indexes[key]=AdaptiveIndex(seal) if prior is None else prior.reseal_copy(seal)
                    result=bounded_search(self._seals[key],location,predicate,from_role,to_role,cue,
                                          index=self._indexes.get(key) if adaptive_bound else None,
                                          geometry=self._geometry.get(key) if geometry_bound else None,**bounds).result
                else:
                    result=search_memory(memory,location,predicate,from_role,to_role,cue,**bounds)
                status=result.status
        require(generation==self.digest(),"experience generation changed during search")
        return CandidateFrame(generation,atlas_pin,encode(route),status,result)

    def search_with_hint(self,location,predicate,from_role,to_role,cue,view64,available_mask,*,
                         predicates=("sense",),width=256,seed=9413,**bounds):
        """Return the unchanged candidate frame and an optional HMCE facet number.

        Only the observer can supply the next value. A second search must pass
        the usual chart, source, scope and ambiguity checks independently.
        """
        require(type(available_mask) is int and 0<=available_mask<2**64,"64D availability mask")
        frame=self.search(location,predicate,from_role,to_role,cue,view64,predicates=predicates,
                          width=width,seed=seed,sealed=True,adaptive_bound=True,**bounds)
        if frame.status!="ambiguous":
            return frame,None
        index=self._indexes[predicates,width,seed]
        hint=index.suggest(frame.search,available_mask & ~cue.mask,bounds.get("level_weight",.5))
        require(frame.generation==self.digest(),"generation changed during facet selection")
        return frame,hint
