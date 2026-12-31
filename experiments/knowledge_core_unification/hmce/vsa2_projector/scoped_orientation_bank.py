"""Immutable detached orientation bank keyed by source-provided context.

Context is an external declared/qualified scope, not learned discovery or
authenticated source truth. The receipt binds exact observed token views
and mention spans, not semantic provenance. A forged/wrong context label
can still misroute; callers must preserve source authority separately.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from hashlib import sha256
import json
import numpy as np
from .role_orientation_interface import PairOrientation,ClauseOrientation,ClauseEvidence,anchor_and_calibrate

VERSION="vsa2.scoped-role-orientation-bank.v2"


def _dump(o):
    return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False)


def _sha(o):
    return sha256(_dump(o).encode()).hexdigest()


def _pin(x):
    if type(x) is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):raise ValueError("source digest")
    return x


def _context(x):
    if type(x) is not str or not x or len(x)>256:raise ValueError("bounded context key")
    return x


def input_pin(tokens,spans):
    v=np.asarray(tokens,dtype="<f8")
    if v.ndim!=2 or v.shape[1]!=64 or not 2<=len(v)<=32 or not np.isfinite(v).all() or np.max(np.abs(v))>1e6:
        raise ValueError("bounded observed token matrix")
    if type(spans) not in (tuple,list) or len(spans)!=2 or any(
        type(s) not in (tuple,list) or len(s)!=2 or any(type(i) is not int for i in s) for s in spans):
        raise ValueError("explicit mention boundaries")
    return _sha({"views":sha256(v.tobytes()).hexdigest(),"shape":list(v.shape),"spans":spans})


def _validate_pair(p):
    """Validate structural consequences of the actual unit-span fitter.

    This cannot re-derive the eigenvector or parity sign without the complete
    labeled pair observations. A trusted snapshot digest is a separate check.
    """
    if type(p) is not PairOrientation or type(p.parity_sign) is not int or p.parity_sign not in (-1,1):
        raise ValueError("valid paired orientation")
    groups=tuple(p.fit_groups);sources=tuple(p.fit_sources)
    if (len(groups)<8 or any(type(g) is not str or not g for g in groups)
        or groups!=tuple(sorted(set(groups))) or len(sources)<len(groups)
        or sources!=tuple(sorted(set(sources)))):
        raise ValueError("canonical unique pair evidence inventory")
    for s in sources:_pin(s)
    support=tuple(tuple(r) for r in p.support)
    if not 2<=len(support)<=2*len(sources) or support!=tuple(sorted(set(support))):
        raise ValueError("canonical distinct pair support")
    w=np.asarray(p.weight,dtype=float);x=np.asarray(support,dtype=float)
    if (w.shape!=(24,) or x.shape!=(len(support),24) or not np.isfinite(w).all()
        or not np.isfinite(x).all() or abs(np.linalg.norm(w)-1.)>1e-8
        or not np.allclose(np.linalg.norm(x,axis=1),1.,atol=1e-8,rtol=0)):
        raise ValueError("unit finite paired direction/support required")
    if type(p.threshold) not in (int,float) or not np.isfinite(p.threshold):
        raise ValueError("finite paired threshold")
    z=np.unique(x@w)
    if len(z)<2 or not np.any(np.abs((z[:-1]+z[1:])*.5-p.threshold)<=1e-8):
        raise ValueError("threshold is not fit-support midpoint")


def _validate_clause_rows(rows):
    for r in rows:
        if type(r) is not ClauseEvidence:
            raise ValueError("typed anchor/calibration evidence required")
        if r.view is not None and abs(np.linalg.norm(r.view)-1.)>1e-8:
            raise ValueError("unit observed span view required")


@dataclass(frozen=True)
class ContextReceipt:
    context:str
    source_sha:str
    view_sha:str
    origin:str="observed"
    def __post_init__(self):
        _context(self.context);_pin(self.source_sha);_pin(self.view_sha)
        if self.origin not in ("observed","inferred","unknown"):raise ValueError("explicit context origin")
    @classmethod
    def from_observation(cls,context,source_sha,tokens,spans,origin="observed"):
        return cls(context,source_sha,input_pin(tokens,spans),origin)


@dataclass(frozen=True)
class Entry:
    context:str
    model:ClauseOrientation
    groups:tuple
    sources:tuple
    anchors:tuple
    calibration:tuple
    def __post_init__(self):
        _context(self.context)
        if (type(self.model) is not ClauseOrientation or type(self.model.positive_slot) is not int
            or self.model.positive_slot not in (0,1) or self.model.radius is None
            or type(self.model.radius) not in (int,float) or type(self.model.margin) not in (int,float)
            or not np.isfinite(self.model.radius) or not np.isfinite(self.model.margin)
            or self.model.radius<0 or self.model.margin<0
            or type(self.model.calibration_coverage) not in (int,float)
            or not .8<=self.model.calibration_coverage<=1):
            raise ValueError("qualified orientation entry required")
        _validate_pair(self.model.pair)
        anchors,cal=tuple(self.anchors),tuple(self.calibration)
        _validate_clause_rows(anchors+cal)
        replay=anchor_and_calibrate(self.model.pair,anchors,cal)
        if replay!=self.model:
            raise ValueError("anchor/calibration replay changed model")
        g=tuple(self.groups);s=tuple(self.sources)
        if g!=tuple(sorted(set(g))) or s!=tuple(sorted(set(s))):raise ValueError("canonical unique evidence")
        if any(type(x) is not str or not x for x in g):raise ValueError("source groups")
        for p in s:_pin(p)
        expected_g=set(self.model.pair.fit_groups)|{r.group for r in anchors+cal}
        expected_s=set(self.model.pair.fit_sources)|{r.source_sha for r in anchors+cal}
        if set(g)!=expected_g or set(s)!=expected_s:
            raise ValueError("source inventory differs from retained evidence")
        _pin(self.model.anchor_pin);_pin(self.model.calibration_pin)
        object.__setattr__(self,"groups",g);object.__setattr__(self,"sources",s)
        object.__setattr__(self,"anchors",anchors);object.__setattr__(self,"calibration",cal)


@dataclass(frozen=True)
class OrientationBank:
    entries:tuple=()
    def __post_init__(self):
        entries=tuple(self.entries)
        if len(entries)>64 or any(type(x) is not Entry for x in entries):
            raise ValueError("bounded orientation bank")
        contexts=set();groups=set();sources=set()
        for e in entries:
            if e.context in contexts or groups.intersection(e.groups) or sources.intersection(e.sources):
                raise ValueError("context or cross-context evidence reuse")
            contexts.add(e.context);groups.update(e.groups);sources.update(e.sources)
        if tuple(sorted(entries,key=lambda e:e.context))!=entries:raise ValueError("canonical context order")
        object.__setattr__(self,"entries",entries)

    def snapshot(self):
        payload={"version":VERSION,"entries":[asdict(e) for e in self.entries]}
        return _dump({"payload":payload,"sha256":_sha(payload)})

    def digest(self):return sha256(self.snapshot().encode()).hexdigest()

    def with_context(self,context,pair,anchors,cal,*,expected_digest):
        if self.digest()!=expected_digest:raise ValueError("stale bank fork")
        _context(context)
        if any(e.context==context for e in self.entries):raise ValueError("existing scope is immutable")
        anchors,cal=tuple(anchors),tuple(cal)
        _validate_pair(pair);_validate_clause_rows(anchors+cal)
        model=anchor_and_calibrate(pair,anchors,cal)
        if model.radius is None:raise ValueError("context calibration did not qualify")
        groups=tuple(sorted(set(pair.fit_groups)|{r.group for r in anchors+cal}))
        sources=tuple(sorted(set(pair.fit_sources)|{r.source_sha for r in anchors+cal}))
        entry=Entry(context,model,groups,sources,anchors,cal)
        # New immutable bank; existing entries and model pins preserved exactly.
        return OrientationBank(tuple(sorted(self.entries+(entry,),key=lambda e:e.context)))

    def predict(self,receipt,tokens,spans):
        def unknown(reason):
            return dict(status="unknown",agent_index=None,patient_index=None,
                        orientation_margin=None,context_distance=None,reason=reason,
                        authority="candidate_only",context_authority="declared_source_context_only")
        if type(receipt) is not ContextReceipt or receipt.origin!="observed":
            return unknown("unqualified_context_receipt")
        if receipt.view_sha!=input_pin(tokens,spans):return unknown("context_view_receipt_mismatch")
        found=[e for e in self.entries if e.context==receipt.context]
        if len(found)!=1:return unknown("context_not_registered")
        e=found[0];q=e.model.predict(tokens,spans)
        return {**q,"context":e.context,"context_model_pin":e.model.digest(),
                "context_authority":"declared_source_context_only"}

    @classmethod
    def restore(cls,blob,*,expected_digest=None):
        """Recompute anchor/calibration and exact evidence scope.

        Optional expected_digest must come from an independently trusted
        committed snapshot; self-rehashed content is not authentication.
        V1 lacked retained anchor/cal rows and is not silently migrated.
        """
        if expected_digest is not None and sha256(blob.encode()).hexdigest()!=_pin(expected_digest):
            raise ValueError("trusted bank snapshot digest mismatch")
        doc=json.loads(blob);payload=doc["payload"]
        if payload["version"]!=VERSION or doc["sha256"]!=_sha(payload):raise ValueError("bank checksum/version")
        entries=[]
        for x in payload["entries"]:
            m=dict(x["model"]);p=dict(m.pop("pair"))
            p["weight"]=tuple(p["weight"]);p["support"]=tuple(tuple(r) for r in p["support"])
            p["fit_groups"]=tuple(p["fit_groups"]);p["fit_sources"]=tuple(p["fit_sources"])
            pair=PairOrientation(**p);_validate_pair(pair)
            model=ClauseOrientation(pair,**m)
            anchors=tuple(ClauseEvidence(**row) for row in x["anchors"])
            cal=tuple(ClauseEvidence(**row) for row in x["calibration"])
            entries.append(Entry(x["context"],model,tuple(x["groups"]),tuple(x["sources"]),anchors,cal))
        bank=cls(tuple(entries))
        if bank.snapshot()!=_dump(doc):raise ValueError("noncanonical bank snapshot")
        return bank
