"""Experimental shared distributed coordinate bundles, not an HKB fact store.

Each immutable segment holds one 256/512D superposition and provenance/key
metadata, no per-entry coordinate payload. Role transforms are invertible
signed permutations. Joint decoding cancels cross-talk when the aggregate
subspace is sufficiently conditioned. This is a bounded numerical codec and
candidate read frame, not proof of additional dimensional capacity.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math
import numpy as np

from .experience import Witness, _hex
from .semantic_atlas import Address, Catalog, Ref, Refused, _dump, _sha, _text

VERSION = "vsa2.grounded-bundle.v1"


@dataclass(frozen=True, order=True)
class Key:
    identity: str
    context: str
    roles: tuple
    episode: int

    def __post_init__(self):
        _text(self.identity); _text(self.context)
        if isinstance(self.roles,str) or not 1 <= len(self.roles) <= 8:
            raise ValueError("ordered role path required")
        object.__setattr__(self,"roles",tuple(_text(r) for r in self.roles))
        if type(self.episode) is not int or not 1 <= self.episode < 2**53:
            raise ValueError("positive immutable episode ID")


@dataclass(frozen=True)
class Entry:
    key: Key
    chart: Ref
    chart_sha: str
    group: str
    source_sha: str
    receipt: str
    sensor: str

    def __post_init__(self):
        for v in (self.chart_sha,self.source_sha,self.receipt): _hex(v)
        _text(self.group); _text(self.sensor)
        if type(self.key) is not Key or type(self.chart) is not Ref:
            raise ValueError("key and chart reference required")


@dataclass(frozen=True)
class Segment:
    id: int
    entries: tuple
    bundle: tuple
    condition: float


def _hadamard(n):
    q=np.ones((1,1))
    while len(q)<n:
        q=np.block([[q,q],[q,-q]])
    return q[:,:64]/math.sqrt(n)


def _signed_permutation(x, token):
    # Reproducible, ordered, contextual transforms; not learned semantics.
    seed=int(_sha(token)[:32],16)
    rng=np.random.Generator(np.random.PCG64(seed))
    idx=rng.permutation(len(x))
    signs=rng.integers(0,2,size=len(x))*2-1
    return signs[:,None]*x[idx]


class Grounding:
    def __init__(self, namespace, width, *, seed=1789, max_condition=20., max_segments=256):
        self.namespace=_text(namespace)
        if type(width) is not int or width not in (256,512):
            raise ValueError("explicit 256/512D width")
        if type(seed) is not int or not 0<=seed<2**53:
            raise ValueError("bounded codec seed")
        if not math.isfinite(max_condition) or not 1<=max_condition<=100:
            raise ValueError("bounded conditioning gate")
        if type(max_segments) is not int or not 1<=max_segments<=1024:
            raise ValueError("bounded segment budget")
        self.width=width; self.seed=seed; self.max_condition=float(max_condition)
        self.max_segments=max_segments; self._segments=(); self._index={}
        self._base=_hadamard(width); self._base.setflags(write=False)

    def theta(self):
        return _sha({"version":VERSION,"namespace":self.namespace,"seed":self.seed,
            "width":self.width,"max_condition":self.max_condition,"max_segments":self.max_segments})

    def basis(self,key):
        if type(key) is not Key:
            raise ValueError("explicit key")
        x=self._base
        # Applying two roles in different order is generically noncommutative.
        for token in [("identity",key.identity),("context",key.context),
                      ("episode",key.episode)]+[("role",r) for r in key.roles]:
            x=_signed_permutation(x,(VERSION,self.seed,self.namespace,self.width,token))
        return x

    def _design(self,entries):
        if not 1 <= len(entries) <= self.width//64:
            raise Refused("64D payload capacity exceeded")
        if len({e.key for e in entries}) != len(entries):
            raise Refused("duplicate keys")
        b=np.concatenate([self.basis(e.key) for e in entries],axis=1)
        singular=np.linalg.svd(b,compute_uv=False)
        cond=float(singular[0]/max(singular[-1],1e-300))
        if not math.isfinite(cond) or cond>self.max_condition:
            raise Refused("distributed binding subspaces ill-conditioned")
        return b,cond

    def _decode(self,segment, *, joint=True):
        b,_=self._design(segment.entries)
        y=np.asarray(segment.bundle,dtype=float)
        if y.shape!=(self.width,) or not np.isfinite(y).all():
            raise Refused("invalid segment vector")
        z=np.linalg.lstsq(b,y,rcond=None)[0] if joint else b.T@y
        if joint and np.linalg.norm(b@z-y)>1e-9*max(1.,np.linalg.norm(y)):
            raise Refused("segment outside qualified binding subspace")
        if not np.isfinite(z).all():
            raise Refused("nonfinite recovered coordinates")
        return z.reshape((-1,64))

    def append(self,catalog,items, *, expected_digest):
        """One atomic immutable shared bundle. No inference or duplicate key write."""
        if type(catalog) is not Catalog or catalog.namespace != self.namespace:
            raise Refused("namespace mismatch")
        if self.digest()!=expected_digest:
            raise Refused("stale grounding append")
        items=tuple(items)
        if len(self._segments)>=self.max_segments or not 1<=len(items)<=self.width//64:
            raise Refused("segment or payload budget exhausted")
        seen=set(self._index)
        groups={e.group for s in self._segments for e in s.entries}
        sources={e.source_sha for s in self._segments for e in s.entries}
        entries=[]; coordinates=[]; original_points=[]
        for key,w in items:
            if (type(key) is not Key or type(w) is not Witness or w.origin!="observed"
                    or key.context!=w.context or key in seen or w.group in groups
                    or w.source_sha in sources):
                raise Refused("duplicate or unqualified observed grounding source")
            seen.add(key); groups.add(w.group); sources.add(w.source_sha)
            route=catalog.route(w.point,w.context)
            if route.status!="routed":
                raise Refused("grounding requires a qualified unambiguous chart route")
            ref=route.candidates[0].chart
            addr=catalog.pin(ref,w.observation())
            entries.append(Entry(key,ref,_sha(asdict(catalog.chart(ref))),w.group,
                                 w.source_sha,addr.receipt,w.sensor))
            coordinates.append(addr.coords); original_points.append(w.point)
        b,cond=self._design(entries)
        y=b@np.asarray(coordinates).reshape(-1)
        segment=Segment(len(self._segments)+1,tuple(entries),tuple(map(float,y)),cond)
        decoded=self._decode(segment)
        error=max(float(np.linalg.norm(np.asarray(catalog.chart(e.chart).decode(z))-x))
                  for e,z,x in zip(entries,decoded,original_points))
        if not math.isfinite(error) or error>1e-8:
            raise Refused("bundle fails observed reconstruction gate")
        self._segments+= (segment,)
        self._index.update({e.key:(segment.id,i) for i,e in enumerate(entries)})
        return {"segment":segment.id,"records":len(entries),"condition":cond,
                "max_ambient_error":error,"m_after":self.digest()}

    def read(self,catalog,key, *, joint=True):
        """Read by stable identity/context/ordered role/episode. Never a fact."""
        if type(catalog) is not Catalog or catalog.namespace!=self.namespace or type(key) is not Key:
            raise ValueError("catalog/key mismatch")
        loc=self._index.get(key)
        if loc is None:
            return {"status":"unknown","authority":"candidate_only","address":None,"point":None}
        sid,i=loc; s=self._segments[sid-1]; e=s.entries[i]
        chart=catalog.chart(e.chart)
        if _sha(asdict(chart))!=e.chart_sha or chart.context!=key.context:
            raise Refused("historical chart identity mismatch")
        z=self._decode(s,joint=joint)[i]
        addr=Address(self.namespace,e.chart,tuple(map(float,z)),e.group,e.receipt)
        point=catalog.resolve(addr)
        return {"status":"candidate" if joint else "control",
                "authority":"candidate_only" if joint else "uncalibrated_control_only","address":addr,
                "point":point,"source_sha":e.source_sha,"sensor":e.sensor,
                "segment":sid,"condition":s.condition,"decoder":"joint" if joint else "direct"}

    def infer(self,catalog,key,role):
        result=self.read(catalog,key)
        if result["status"]!="candidate":
            return {"status":"unknown","authority":"inferred_only","point":None}
        return catalog.infer_pinned(result["address"],role)

    def snapshot(self):
        data={"version":VERSION,"namespace":self.namespace,"width":self.width,
            "seed":self.seed,"max_condition":self.max_condition,"max_segments":self.max_segments,
            "segments":[asdict(s) for s in self._segments]}
        return _dump({"payload":data,"sha256":_sha(data)})

    def digest(self):
        return sha256(self.snapshot().encode()).hexdigest()

    @classmethod
    def restore(cls,blob):
        doc=json.loads(blob); data=doc["payload"]
        if doc["sha256"]!=_sha(data) or data["version"]!=VERSION:
            raise Refused("grounding snapshot checksum/version")
        m=cls(data["namespace"],data["width"],seed=data["seed"],
              max_condition=data["max_condition"],max_segments=data["max_segments"])
        groups=set(); sources=set()
        if len(data["segments"])>m.max_segments:
            raise Refused("snapshot segment budget exceeded")
        for raw in data["segments"]:
            entries=[]
            for row in raw["entries"]:
                row=dict(row); row["key"]=Key(**row["key"]); row["chart"]=Ref(**row["chart"])
                e=Entry(**row)
                if e.key in m._index or e.group in groups or e.source_sha in sources:
                    raise Refused("snapshot duplicate provenance")
                groups.add(e.group); sources.add(e.source_sha); entries.append(e)
            if raw["id"]!=len(m._segments)+1:
                raise Refused("snapshot segment sequence")
            s=Segment(raw["id"],tuple(entries),tuple(raw["bundle"]),raw["condition"])
            _,cond=m._design(entries)
            if not math.isclose(s.condition,cond,rel_tol=1e-9,abs_tol=1e-9):
                raise Refused("snapshot condition receipt")
            m._decode(s)
            m._segments+=(s,)
            m._index.update({e.key:(s.id,i) for i,e in enumerate(entries)})
        if m.snapshot()!=_dump(doc):
            raise Refused("noncanonical grounding snapshot")
        return m
