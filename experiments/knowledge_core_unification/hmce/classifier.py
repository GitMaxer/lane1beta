"""Experimental HMCE-64 typed perceptual field. Predictions are never UKC evidence.

Each axis owns eight independent label channels. Each channel learns only from
explicit positive/negative source annotations, with disjoint calibration groups.
Unknown is not zero/negative evidence. The 64D UKC identity anchor stays separate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re
import unicodedata

AXES = (
    ("topology", ("core", "hub", "bridge", "path", "cluster", "leaf", "anomaly", "lacuna")),
    ("role", ("agent", "patient", "predicate", "instrument", "attribute", "locus", "cause", "goal")),
    ("semiotics", ("literal", "metaphor", "metonymy", "irony", "hyperbole", "symbol", "formal", "euphemism")),
    ("epistemics", ("axiom", "empirical", "consensus", "hypothesis", "opinion", "anecdote", "myth", "fabrication")),
    ("time", ("atemporal", "archive", "genesis", "current", "trend", "cycle", "forecast", "obsolete")),
    ("origin", ("sensor", "reasoning", "insight", "document", "authority", "tradition", "experiment", "postulate")),
    ("scale", ("micro", "component", "system", "social", "global", "meta", "pattern", "cosmic")),
    ("pragmatics", ("declarative", "procedural", "normative", "evaluative", "warning", "heuristic", "generative", "phatic")),
)
SCHEMA = "hmce2:typed-perception:v1"
LABELS = tuple(f"{a}.{c}" for a, cs in AXES for c in cs)
# A fields are a separate semantic schema, not numbers projected into the UKC
# anchor. Actual measured value, unit, interval, provenance and owner belong
# to the UKC/typed atlas; this module does not fabricate them from text.
PARAMETER_FIELDS = (
    ("topology", ("connectome_address", "abstraction", "hierarchy", "centrality", "direction", "association", "domain", "mereology")),
    ("role", ("agent", "predicate", "patient", "instrument", "attribute", "causality", "source_goal", "beneficiary")),
    ("semiotics", ("literality", "trope", "compression", "modality", "register", "polysemy", "presupposition", "explicitness")),
    ("epistemics", ("confidence", "truth_kind", "source", "falsifiability", "consensus", "freshness", "contradiction", "completeness")),
    ("time", ("coordinate", "duration", "frequency", "aspect", "reversibility", "rate", "order", "age")),
    ("logic", ("quantifier", "polarity", "alethic_modality", "fuzziness", "quantity_unit", "precision", "comparison", "deontic_modality")),
    ("pragmatics", ("valence", "arousal", "utility", "priority", "risk", "intent", "ethics", "novelty")),
    ("context", ("culture", "environment", "access", "complexity", "executability", "reflexivity", "sensitivity", "version")),
)

def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode()).hexdigest()

def raw_check(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= 8192:
        raise ValueError("bounded UTF-8 bytes required")
    raw.decode("utf-8", errors="strict")

def fields(raw):
    """Lossless byte spans; delimiter handling is segmentation, not a parser."""
    raw_check(raw)
    for m in re.finditer(rb"[^;\n]+", raw):
        chunk = m.group()
        start = m.start() + len(chunk) - len(chunk.lstrip())
        end = m.end() - len(chunk) + len(chunk.rstrip())
        if start < end:
            yield start, end

def features(raw):
    txt = unicodedata.normalize("NFC", raw.decode()).casefold()
    words = re.findall(r"\w+|[^\w\s]", txt, flags=re.UNICODE)
    out = Counter()
    for w in words:
        out["w:" + w] += 2.
        if len(w) >= 4 and w.isalnum():
            z = "^" + w + "$"
            for i in range(len(z)-2):
                out["c:" + z[i:i+3]] += .35
    for a,b in zip(words, words[1:]):
        out["b:" + a + "/" + b] += .8
    return out

def _normalize(f, weights):
    v = {k: math.sqrt(n)*weights[k] for k,n in f.items() if k in weights}
    norm = math.sqrt(sum(x*x for x in v.values()) + sum(n for k,n in f.items() if k not in weights))
    return {k:x/norm for k,x in v.items()} if norm else {}

def _dot(a,b):
    if len(a)>len(b):
        a,b=b,a
    return sum(v*b.get(k,0.) for k,v in a.items())

@dataclass(frozen=True)
class Observation:
    source: str
    group: str
    revision: int
    split: str
    raw: bytes
    labels: tuple[tuple[str,int], ...]

    def validate(self):
        raw_check(self.raw)
        if not all(type(x) is str and 0<len(x)<=256 for x in (self.source,self.group)):
            raise ValueError("source/group")
        if type(self.revision) is not int or self.revision<0 or self.split not in ("fit","cal"):
            raise ValueError("revision/split")
        if type(self.labels) is not tuple or not self.labels or len(self.labels)>64:
            raise ValueError("explicit nonempty labels")
        if any(type(x) is not tuple or len(x)!=2 or x[0] not in LABELS or
               type(x[1]) is not int or x[1] not in ((-1,1) if self.split=="fit" else (-1,0,1)) for x in self.labels):
            raise ValueError("invalid explicit label")
        if len(dict(self.labels))!=len(self.labels):
            raise ValueError("contradictory/duplicate annotation in one row")

    @property
    def pin(self):
        return digest([self.source,self.group,self.revision,self.split,
                       sha256(self.raw).hexdigest(),sorted(self.labels)])

@dataclass(frozen=True)
class Cell:
    label: str
    status: str
    score: float
    support: float
    witness_pins: tuple[str,...]
    model_pin: str

    @property
    def sign(self):
        return 1 if self.status=="candidate_positive" else -1 if self.status=="candidate_negative" else 0

@dataclass(frozen=True)
class Unit:
    start: int
    end: int
    cells: tuple[Cell,...]

@dataclass(frozen=True)
class Profile:
    raw_sha256: str
    atlas_pin: str
    units: tuple[Unit,...]
    authority: bool = False
    execution_permitted: bool = False

    def geometry(self, unit=0):
        """8x8 signed candidate scores + explicit validity mask; not an anchor."""
        if not self.units:
            raise ValueError("no textual unit")
        cells=self.units[unit].cells
        return (tuple(tuple(c.sign*abs(c.score) for c in cells[i:i+8]) for i in range(0,64,8)),
                tuple(tuple(bool(c.sign) for c in cells[i:i+8]) for i in range(0,64,8)))

    def lacunae(self, unit=0):
        """Unresolved classifier channels, not claims that world knowledge is absent."""
        return tuple(c.label for c in self.units[unit].cells if c.status=="unknown")

class _Channel:
    """Group-balanced contrastive prototype retrieval + selective calibration."""
    def __init__(self,label,rows):
        self.label=label
        self.pin=digest([SCHEMA,label,sorted(r.pin for r in rows)])
        fit=sorted((r for r in rows if r.split=="fit"),key=lambda r:r.source)
        cal=sorted((r for r in rows if r.split=="cal"),key=lambda r:r.source)
        self.ready=False
        self.thresholds={}
        self.conflicts=set()
        by_raw=defaultdict(set)
        for r in rows:
            sign=dict(r.labels)[label]
            if sign:
                by_raw[r.raw].add(sign)
        self.conflicts={raw for raw,s in by_raw.items() if len(s)>1}
        self.withhold={r.raw for r in cal if dict(r.labels)[label]==0}
        # Conflicting sources cannot contaminate predictions on *nearby* text.
        fit=[r for r in fit if r.raw not in self.conflicts and r.raw not in self.withhold]
        if any(len({r.group for r in fit if dict(r.labels)[label]==s})<2 for s in (-1,1)):
            return
        feats=[features(r.raw) for r in fit]
        # Fit-only inverse document frequency, then contrastive sign prototypes;
        # unannotated observations never enter this channel.
        df=Counter(k for f in feats for k in f)
        self.weights={k: 1.+math.log((1+len(fit))/(1+n)) for k,n in df.items()}
        self.rows=tuple((dict(r.labels)[label],r.group,r.pin,_normalize(f,self.weights))
                        for r,f in zip(fit,feats))
        # Calibrate each sign independently. Threshold selection maximizes
        # correct distinct-group coverage subject to zero errors on annotated
        # calibration groups and at least two correct independent groups.
        scored=[]
        for r in cal:
            if r.raw in self.conflicts:
                continue
            score,support,pins=self.score(r.raw)
            scored.append((dict(r.labels)[label],r.group,score,support))
        for sign in (-1,1):
            # A selective head must have observed calibration counterexamples too.
            if len({g for y,g,_,_ in scored if y==-sign})<2:
                continue
            best=None
            for margin in (.025,.05,.1,.15,.25,.35,.5):
                for floor in (.10,.20,.30,.40,.50,.60,.70):
                    chosen=[(y,g) for y,g,m,s in scored if sign*m>=margin and s>=floor]
                    good={g for y,g in chosen if y==sign}
                    if len(good)<2 or any(y!=sign for y,_ in chosen):
                        continue
                    key=(len(good),margin,floor)
                    if best is None or key>best[0]:
                        best=(key,(margin,floor))
            if best is not None:
                self.thresholds[sign]=best[1]
        self.ready=bool(self.thresholds)

    def score(self, raw):
        q=_normalize(features(raw),self.weights)
        best={-1:{},1:{}}
        for sign,group,pin,v in self.rows:
            score=_dot(q,v)
            prev=best[sign].get(group,(-1.,""))
            if (score,pin)>prev:
                best[sign][group]=(score,pin)
        heads={s:sorted(g.values(),reverse=True)[:2] for s,g in best.items()}
        # The weaker of two independent groups bounds each support.
        supports={s:min(x[0] for x in h) for s,h in heads.items()}
        margin=supports[1]-supports[-1]
        sign=1 if margin>0 else -1
        return margin,supports[sign],tuple(sorted(p for h in heads.values() for _,p in h))

    def predict(self,raw):
        if raw in self.conflicts:
            return Cell(self.label,"conflict",0.,0.,(),self.pin)
        if raw in self.withhold:
            return Cell(self.label,"unknown",0.,0.,(),self.pin)
        if not self.ready:
            return Cell(self.label,"unknown",0.,0.,(),self.pin)
        score,support,pins=self.score(raw)
        sign=1 if score>0 else -1
        threshold=self.thresholds.get(sign)
        status="unknown"
        if threshold and sign*score>=threshold[0] and support>=threshold[1]:
            status="candidate_positive" if sign==1 else "candidate_negative"
        return Cell(self.label,status,score,support,pins,self.pin)

class Atlas:
    """In-memory source ledger. Updates are validated and staged atomically.

    A source is assigned to exactly one evidence split for its whole lifetime.
    Revision/retraction invalidates only dependent channels; old whole-profile
    receipts are rejected. No external provenance authentication is claimed.
    """
    def __init__(self, observations=(), *, max_sources=4096):
        if type(max_sources) is not int or not 1<=max_sources<=65536:
            raise ValueError("source cap")
        self.max_sources=max_sources
        self._active={}
        self._heads={}
        self._group_split={}
        self._channels={label:_Channel(label,()) for label in LABELS}
        for row in observations:
            self.observe(row)

    @property
    def pin(self):
        return digest([SCHEMA,sorted(self._heads.items()), [self._channels[k].pin for k in LABELS]])

    def _replace(self,source,active,heads,groups):
        old=self._active.get(source)
        new=active.get(source)
        affected=set(dict(old.labels) if old else ())|set(dict(new.labels) if new else ())
        staged=dict(self._channels)
        for k in affected:
            staged[k]=_Channel(k, [r for r in active.values() if k in dict(r.labels)])
        self._active,self._heads,self._group_split,self._channels=active,heads,groups,staged

    def observe(self,row):
        if type(row) is not Observation:
            raise TypeError("Observation")
        row.validate()
        previous=self._heads.get(row.source)
        if previous:
            rev,pin,group,split=previous
            if (group,split)!=(row.group,row.split):
                raise ValueError("source provenance cannot migrate")
            if row.revision==rev and row.pin==pin and row.source in self._active:
                return
            if row.revision!=rev+1:
                raise ValueError("source revision must advance exactly one")
        elif row.revision!=0 or len(self._heads)>=self.max_sources:
            raise ValueError("initial revision/source cap")
        if self._group_split.get(row.group,row.split)!=row.split:
            raise ValueError("fit/cal provenance leakage")
        active=dict(self._active);active[row.source]=row
        heads=dict(self._heads);heads[row.source]=(row.revision,row.pin,row.group,row.split)
        groups=dict(self._group_split);groups[row.group]=row.split
        self._replace(row.source,active,heads,groups)

    def retract(self,source,revision):
        old=self._active.get(source)
        if old is None or type(revision) is not int or revision!=old.revision+1:
            raise ValueError("stale/missing source")
        active=dict(self._active);del active[source]
        heads=dict(self._heads);heads[source]=(revision,"retracted",old.group,old.split)
        self._replace(source,active,heads,dict(self._group_split))

    def profile(self,raw,*,segment=True):
        raw_check(raw)
        spans=tuple(fields(raw)) if segment else ((0,len(raw)),)
        units=tuple(Unit(a,b,tuple(self._channels[k].predict(raw[a:b]) for k in LABELS))
                    for a,b in spans)
        return Profile(sha256(raw).hexdigest(),self.pin,units)

    def current(self,raw,profile,*,segment=True):
        return type(profile) is Profile and profile==self.profile(raw,segment=segment)

    def typed_role_candidate(self,raw,compiler):
        """Read-only bridge to the existing UKC input compiler. Preserve its
        exact output; attach a proposal only. No observation registration."""
        candidate=compiler.compile(raw)
        if candidate.get("status")=="candidate" and (candidate.get("authority") is not False or
                candidate.get("source_raw_sha256")!=sha256(raw).hexdigest()):
            raise ValueError("unqualified or mismatched role candidate")
        return {"role_candidate":candidate,"typed_profile":self.profile(raw),
                "authority":False,"execution_permitted":False}

def typed_distance(a,b,unit_a=0,unit_b=0):
    """Axis-balanced distance on jointly admitted channels only.
    Returns (distance or None, common channels, common axes); not ID similarity.
    Missing/unknown is not treated as identical or as negative."""
    cells_a,cells_b=a.units[unit_a].cells,b.units[unit_b].cells
    per_axis=[];n=0
    for i in range(0,64,8):
        d=[abs(x.sign-y.sign)/2 for x,y in zip(cells_a[i:i+8],cells_b[i:i+8]) if x.sign and y.sign]
        if d:
            per_axis.append(sum(d)/len(d));n+=len(d)
    return (sum(per_axis)/len(per_axis) if per_axis else None,n,len(per_axis))
