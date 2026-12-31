"""Coactivation-trained orthogonal role layout and metabolically budgeted read.

Experimental *codec* over one 64D chart payload. H=256/512 is mathematical
width, not the intrinsic geometry dimension, number of semantic categories,
or achieved cognitive capacity. No native/HKB write grant.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math
import numpy as np

from .experience import Witness, _hex
from .grounding import Key, Entry
from .semantic_atlas import Address, Catalog, Ref, Refused, _dump, _sha, _text

VERSION="vsa2.resonant-binding.v1"


def _path(v):
    if isinstance(v,str) or not 1<=len(v)<=8:
        raise ValueError("ordered role path required")
    return tuple(_text(x) for x in v)


@dataclass(frozen=True)
class RoleEpisode:
    group:str
    source_sha:str
    context:str
    paths:tuple
    origin:str="observed"

    def __post_init__(self):
        _text(self.group);_hex(self.source_sha);_text(self.context)
        if not 1<=len(self.paths)<=8:
            raise ValueError("bounded coactivation")
        object.__setattr__(self,"paths",tuple(_path(v) for v in self.paths))
        if self.origin not in ("observed","inferred"):
            raise ValueError("explicit provenance")


@dataclass(frozen=True)
class WidthLayout:
    width:int
    slots:tuple  # (ordered role path, integer slot)
    fit_eligible:int
    fit_pass:int
    cal_eligible:int
    cal_pass:int
    cal_total:int

    def __post_init__(self):
        if type(self.width) is not int or self.width not in (256,512):
            raise ValueError("invalid width")
        slots=tuple((_path(v),k) for v,k in self.slots)
        if (len(slots)>64 or len({v for v,k in slots})!=len(slots)
                or any(type(k) is not int or not 0<=k<self.width//64 for v,k in slots)):
            raise ValueError("invalid role placement")
        object.__setattr__(self,"slots",slots)
        counts=(self.fit_eligible,self.fit_pass,self.cal_eligible,self.cal_pass,self.cal_total)
        if (any(type(n) is not int or n<0 for n in counts) or self.fit_pass>self.fit_eligible
                or self.cal_pass>self.cal_eligible or self.cal_eligible>self.cal_total):
            raise ValueError("invalid calibration counts")

    @property
    def qualified(self):
        return self.cal_eligible>=8 and self.cal_pass/self.cal_eligible>=.90

    def assignment(self,paths):
        lookup=dict(self.slots);paths=tuple(_path(x) for x in paths)
        if not self.qualified:return None,"layout_not_calibrated"
        if not 1<=len(paths)<=self.width//64:return None,"payload_width_exceeded"
        if any(p not in lookup for p in paths):return None,"unknown_role_path"
        slots=tuple(lookup[p] for p in paths)
        if len(set(slots))!=len(slots):return None,"role_subspace_collision"
        return slots,"qualified"


@dataclass(frozen=True)
class RoleLayout:
    namespace:str
    context:str
    revision:int
    widths:tuple
    groups:tuple
    sources:tuple
    evidence_sha:str

    def __post_init__(self):
        _text(self.namespace);_text(self.context);_hex(self.evidence_sha)
        if type(self.revision) is not int or not 1<=self.revision<2**53:
            raise ValueError("positive layout revision")
        object.__setattr__(self,"widths",tuple(self.widths))
        if tuple(w.width for w in self.widths)!=(256,512) or any(type(w) is not WidthLayout for w in self.widths):
            raise ValueError("both width layouts required")
        g,s=tuple(self.groups),tuple(self.sources)
        if len(g)!=len(s) or len(g)<20 or len(g)>512 or len(set(g))!=len(g) or len(set(s))!=len(s):
            raise ValueError("independent fit/cal group receipts")
        for v in g+s:_hex(v)
        object.__setattr__(self,"groups",g);object.__setattr__(self,"sources",s)

    def digest(self):return _sha(asdict(self))

    def width(self,n):
        if n not in (256,512):raise ValueError("width")
        return self.widths[0 if n==256 else 1]


def _color(episodes,width):
    """Deterministic weighted DSATUR + coordinate descent, fit-only.

    The learned parameter is role-path placement, not a learned definition of
    the role. No identity, target vector, or calibration row tunes the layout.
    """
    cap=width//64
    paths=sorted({p for e in episodes for p in e.paths})
    if len(paths)>64:raise Refused("role vocabulary exceeds bounded layout")
    edges={p:{} for p in paths}
    for e in episodes:
        present=sorted(set(e.paths))
        for i,p in enumerate(present):
            for q in present[i+1:]:
                edges[p][q]=edges[p].get(q,0)+1
                edges[q][p]=edges[q].get(p,0)+1
    colors={}
    def cost(p,k):
        return sum(w for q,w in edges[p].items() if colors.get(q)==k)
    while len(colors)<len(paths):
        p=min((p for p in paths if p not in colors),
              key=lambda p:(-len({colors[q] for q in edges[p] if q in colors}),
                            -sum(edges[p].values()),p))
        colors[p]=min(range(cap),key=lambda k:(cost(p,k),sum(v==k for v in colors.values()),k))
    for _ in range(8):
        changed=False
        for p in paths:
            old=colors[p];new=min(range(cap),key=lambda k:(cost(p,k),k!=old,k))
            if cost(p,new)<cost(p,old):colors[p]=new;changed=True
        if not changed:break
    return tuple(sorted(colors.items()))


def _eligible(e,width):
    return len(e.paths)<=width//64  # repeated path is included as a failure, not excluded


def _passes(paths,slots):
    lookup=dict(slots)
    return all(p in lookup for p in paths) and len({lookup[p] for p in paths})==len(paths)


def learn_layout(namespace,context,fit,cal,*,revision=1):
    fit,cal=tuple(fit),tuple(cal)
    if len(fit)<12 or len(cal)<8 or len(fit)+len(cal)>512:
        raise Refused("insufficient or excessive witnessed coactivation groups")
    groups=set();sources=set()
    for e in fit+cal:
        if (type(e) is not RoleEpisode or e.context!=context or e.origin!="observed"
                or e.group in groups or e.source_sha in sources):
            raise Refused("duplicate, inferred or cross-context role episode")
        groups.add(e.group);sources.add(e.source_sha)
    widths=[]
    for width in (256,512):
        f=[e for e in fit if _eligible(e,width)];c=[e for e in cal if _eligible(e,width)]
        slots=_color(f,width)
        widths.append(WidthLayout(width,slots,len(f),sum(_passes(e.paths,slots) for e in f),
                                  len(c),sum(_passes(e.paths,slots) for e in c),len(cal)))
    out=RoleLayout(namespace,context,revision,tuple(widths),tuple(sorted(_sha(g) for g in groups)),
                   tuple(sorted(sources)),_sha({"fit":[asdict(e) for e in fit],"cal":[asdict(e) for e in cal]}))
    if not any(w.qualified for w in out.widths):
        raise Refused("no role layout independently qualified")
    return out


@dataclass(frozen=True)
class MetabolicState:
    """Explicit normalized policy inputs (not physical joules or chemistry model)."""
    atp_reserve:float
    ado_burden:float

    def __post_init__(self):
        if not all(math.isfinite(x) and 0<=x<=1 for x in (self.atp_reserve,self.ado_burden)):
            raise ValueError("normalized finite ATP/Ado policy inputs")

    def ceiling(self):
        if self.atp_reserve<.25 or self.ado_burden>.75:return 0
        if self.atp_reserve<.65 or self.ado_burden>.35:return 256
        return 512


def metabolism_from_arrays(atp,ado,reference_atp,reference_ado):
    """Measured arrays -> relative adapter; no native mutation or fitted energy law."""
    a,d,ra,rd=(np.asarray(v,dtype=float) for v in (atp,ado,reference_atp,reference_ado))
    if (a.shape!=ra.shape or d.shape!=rd.shape or a.shape!=d.shape or not a.size
            or any(not np.isfinite(v).all() for v in (a,d,ra,rd)) or float(ra.mean())<=0):
        raise ValueError("finite matched native/reference chemistry arrays")
    return MetabolicState(float(np.clip(a.mean()/ra.mean(),0,1)),
                          float(np.clip(d.mean()-rd.mean(),0,1)))


def choose_width(layout,paths,state,*,max_width=512):
    if type(layout) is not RoleLayout or type(state) is not MetabolicState or max_width not in (256,512):
        raise ValueError("explicit layout/metabolic budget")
    paths=tuple(_path(v) for v in paths)
    if not 1<=len(paths)<=8:raise ValueError("one to eight roles")
    ceiling=min(state.ceiling(),max_width);reasons={};qualified=[]
    for width in (256,512):
        slots,reason=layout.width(width).assignment(paths)
        reasons[str(width)]=reason if slots is None else "deferred_metabolic_budget" if width>ceiling else "qualified"
        if slots is not None and width<=ceiling:qualified.append((width,slots))
    if not qualified:return {"status":"deferred_or_unqualified","width":None,"slots":None,"ceiling":ceiling,"reasons":reasons}
    width,slots=qualified[0]
    return {"status":"qualified","width":width,"slots":slots,"ceiling":ceiling,"reasons":reasons,
            "layout_revision":layout.revision,"layout_sha":layout.digest()}


def fwht(v):
    """Orthonormal Walsh-Hadamard, O(H log H), self-inverse."""
    a=np.asarray(v,dtype=float).copy()
    if a.ndim!=1 or len(a) not in (256,512) or not np.isfinite(a).all():
        raise ValueError("finite 256/512D vector")
    h=1
    while h<len(a):
        r=a.reshape(-1,2*h);u=r[:,:h].copy();w=r[:,h:].copy()
        r[:,:h]=u+w;r[:,h:]=u-w;h*=2
    return a/math.sqrt(len(a))


def _key_transform(key,namespace,width):
    # Within-subspace reversible identity/episode binding. Role placement is
    # learned; these inner signed permutations remain fixed.
    rng=np.random.Generator(np.random.PCG64(int(_sha([VERSION,namespace,width,asdict(key)])[:32],16)))
    return rng.permutation(64),rng.integers(0,2,size=64)*2-1


@dataclass(frozen=True)
class ResonantSegment:
    id:int
    layout_revision:int
    layout_sha:str
    width:int
    slots:tuple
    entries:tuple
    bundle:tuple


class ResonantMemory:
    """Append-only distributed segments and versioned role layout state M."""
    def __init__(self,namespace,context,*,max_segments=256):
        self.namespace=_text(namespace);self.context=_text(context)
        if type(max_segments) is not int or not 1<=max_segments<=1024:raise ValueError("segment limit")
        self.max_segments=max_segments;self._layouts=();self._segments=();self._index={}
        self._chart_hashes={}  # derived cache; no coordinates, excluded from M
        self._layout_hashes=()

    def theta(self):
        return _sha([VERSION,self.namespace,self.context,self.max_segments,"orthonormal-fwht","atp-ado-policy-v1"])

    def install(self,layout,*,expected_digest):
        if self.digest()!=expected_digest:raise Refused("stale layout install")
        if (type(layout) is not RoleLayout or layout.namespace!=self.namespace or layout.context!=self.context
                or layout.revision!=len(self._layouts)+1 or not any(w.qualified for w in layout.widths)):
            raise Refused("incompatible role layout revision")
        for old in self._layouts:
            if set(old.groups)&set(layout.groups) or set(old.sources)&set(layout.sources):
                raise Refused("layout revision must use fresh source groups")
        self._layouts+=(layout,)
        self._layout_hashes+=(layout.digest(),)
        return self.digest()

    def _chart_sha(self,catalog,ref):
        chart=catalog.chart(ref);cached=self._chart_hashes.get(ref)
        if cached is None or cached[0] is not chart:
            cached=(chart,_sha(asdict(chart)));self._chart_hashes[ref]=cached
        return cached[1]

    def _layout(self,s):
        if not 1<=s.layout_revision<=len(self._layouts):raise Refused("unknown historical layout")
        l=self._layouts[s.layout_revision-1]
        if self._layout_hashes[s.layout_revision-1]!=s.layout_sha:raise Refused("historical layout digest mismatch")
        slots,reason=l.width(s.width).assignment([e.key.roles for e in s.entries])
        if slots!=s.slots:raise Refused("historical slot schedule mismatch: "+reason)
        return l

    def _coefficients(self,s):
        self._layout(s)
        if len(s.bundle)!=s.width:raise Refused("wrong mathematical bundle width")
        z=fwht(s.bundle)
        unused=np.ones(s.width,dtype=bool)
        for slot in s.slots:unused[slot*64:(slot+1)*64]=False
        if np.linalg.norm(z[unused])>1e-9*max(1.,np.linalg.norm(z)):
            raise Refused("bundle leakage outside qualified layout")
        return z

    def _coordinate(self,s,z,i):
        start=s.slots[i]*64
        perm,sign=_key_transform(s.entries[i].key,self.namespace,s.width)
        x=np.empty(64);x[perm]=z[start:start+64]*sign
        return x

    def _decoded(self,s):
        z=self._coefficients(s)
        return [self._coordinate(s,z,i) for i in range(len(s.entries))]

    def append(self,catalog,items,state,*,expected_digest,max_width=512):
        if self.digest()!=expected_digest:raise Refused("stale segment append")
        if type(catalog) is not Catalog or catalog.namespace!=self.namespace or not self._layouts:
            raise Refused("same catalog and installed layout required")
        items=tuple(items)
        if not 1<=len(items)<=8 or len(self._segments)>=self.max_segments:
            raise Refused("segment budget")
        existing=set(self._index);groups={e.group for s in self._segments for e in s.entries}
        sources={e.source_sha for s in self._segments for e in s.entries}
        for key,w in items:
            if (type(key) is not Key or type(w) is not Witness or key.context!=self.context
                    or w.context!=self.context or w.origin!="observed" or key in existing
                    or w.group in groups or w.source_sha in sources):
                raise Refused("duplicate, inferred or cross-context experience")
            existing.add(key);groups.add(w.group);sources.add(w.source_sha)
        layout=self._layouts[-1];plan=choose_width(layout,[k.roles for k,w in items],state,max_width=max_width)
        if plan["status"]!="qualified":
            return {**plan,"m_after":self.digest(),"authority":"candidate_only"}
        entries=[];xs=[];original=[];width=plan["width"];coeff=np.zeros(width)
        for (key,w),slot in zip(items,plan["slots"]):
            route=catalog.route(w.point,w.context)
            if route.status!="routed":raise Refused("unqualified atlas routing")
            ref=route.candidates[0].chart;addr=catalog.pin(ref,w.observation())
            e=Entry(key,ref,self._chart_sha(catalog,ref),w.group,w.source_sha,addr.receipt,w.sensor)
            entries.append(e);original.append(w.point);xs.append(addr.coords)
            perm,sign=_key_transform(key,self.namespace,width)
            coeff[slot*64:(slot+1)*64]=np.asarray(addr.coords)[perm]*sign
        s=ResonantSegment(len(self._segments)+1,layout.revision,layout.digest(),width,plan["slots"],
                           tuple(entries),tuple(map(float,fwht(coeff))))
        decoded=self._decoded(s)
        err=max(float(np.linalg.norm(np.asarray(catalog.chart(e.chart).decode(z))-x))
                for e,z,x in zip(entries,decoded,original))
        if not math.isfinite(err) or err>1e-8:raise Refused("ambient reconstruction gate")
        self._segments+=(s,);self._index.update({e.key:(s.id,i) for i,e in enumerate(entries)})
        return {**plan,"segment":s.id,"max_ambient_error":err,"m_after":self.digest(),"authority":"candidate_only"}

    def read(self,catalog,key,state):
        if type(catalog) is not Catalog or catalog.namespace!=self.namespace or type(key) is not Key or type(state) is not MetabolicState:
            raise ValueError("explicit read contract")
        loc=self._index.get(key)
        if loc is None:return {"status":"unknown","authority":"candidate_only","point":None,"address":None}
        sid,i=loc;s=self._segments[sid-1];e=s.entries[i]
        if s.width>state.ceiling():
            return {"status":"deferred_metabolic_budget","authority":"candidate_only","point":None,
                    "address":None,"required_width":s.width,"ceiling":state.ceiling()}
        if self._chart_sha(catalog,e.chart)!=e.chart_sha or catalog.chart(e.chart).context!=key.context:
            raise Refused("historical chart identity mismatch")
        z=self._coordinate(s,self._coefficients(s),i)
        addr=Address(self.namespace,e.chart,tuple(map(float,z)),e.group,e.receipt)
        return {"status":"candidate","authority":"candidate_only","address":addr,"point":catalog.resolve(addr),
                "source_sha":e.source_sha,"sensor":e.sensor,"width":s.width,"segment":sid,
                "layout_revision":s.layout_revision,"layout_sha":s.layout_sha,"chart_coordinate_width":64,
                "decoder":"orthogonal_fwht"}

    def snapshot(self):
        data={"version":VERSION,"namespace":self.namespace,"context":self.context,"max_segments":self.max_segments,
              "layouts":[asdict(l) for l in self._layouts],"segments":[asdict(s) for s in self._segments]}
        return _dump({"payload":data,"sha256":_sha(data)})

    def digest(self):return sha256(self.snapshot().encode()).hexdigest()

    @classmethod
    def restore(cls,blob):
        doc=json.loads(blob);p=doc["payload"]
        if doc["sha256"]!=_sha(p) or p["version"]!=VERSION:raise Refused("snapshot checksum/version")
        m=cls(p["namespace"],p["context"],max_segments=p["max_segments"])
        for raw in p["layouts"]:
            l=dict(raw);l["widths"]=tuple(WidthLayout(**w) for w in l["widths"])
            m.install(RoleLayout(**l),expected_digest=m.digest())
        groups=set();sources=set()
        if len(p["segments"])>m.max_segments:raise Refused("segment budget")
        for row in p["segments"]:
            es=[]
            for raw in row["entries"]:
                r=dict(raw);r["key"]=Key(**r["key"]);r["chart"]=Ref(**r["chart"]);e=Entry(**r)
                if (e.key in m._index or e.key in {q.key for q in es} or e.key.context!=m.context
                        or e.group in groups or e.source_sha in sources):raise Refused("duplicate/foreign source")
                groups.add(e.group);sources.add(e.source_sha);es.append(e)
            s=ResonantSegment(row["id"],row["layout_revision"],row["layout_sha"],row["width"],
                               tuple(row["slots"]),tuple(es),tuple(row["bundle"]))
            if s.id!=len(m._segments)+1:raise Refused("segment sequence")
            m._decoded(s)
            m._segments+=(s,);m._index.update({e.key:(s.id,i) for i,e in enumerate(es)})
        if m.snapshot()!=_dump(doc):raise Refused("noncanonical snapshot")
        return m
