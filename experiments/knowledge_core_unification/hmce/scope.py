"""Experimental, independently qualified assertion-scope veto.

Learn lexical scope cues from disjoint annotated sources, never infer truth.
A veto withholds all category proposals *within the segment*, not the UKC
role candidate and not other segments. Conservative; false veto is possible.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from classifier import features, raw_check, digest, Profile

@dataclass(frozen=True)
class ScopeObservation:
    source: str
    group: str
    split: str
    raw: bytes
    asserted: bool

    def validate(self):
        raw_check(self.raw)
        if (type(self.asserted) is not bool or self.split not in ("fit","cal")
            or any(type(x) is not str or not 0<len(x)<=256 for x in (self.source,self.group))):
            raise ValueError("invalid scope observation")

    @property
    def pin(self):
        return digest([self.source,self.group,self.split,self.raw.hex(),self.asserted])

def lexical(raw):
    return {f for f in features(raw) if f.startswith(("w:","b:"))}

class Scope:
    def __init__(self,records):
        rows=tuple(records)
        if len(rows)>4096:raise ValueError("scope cap")
        splits={};ids={}
        for r in rows:
            if type(r) is not ScopeObservation:raise TypeError("scope row")
            r.validate()
            if r.source in ids:raise ValueError("duplicate scope source")
            ids[r.source]=r
            if splits.setdefault(r.group,r.split)!=r.split:raise ValueError("group leakage")
        support=defaultdict(lambda:defaultdict(dict))
        for r in rows:
            for f in lexical(r.raw):
                support[f][r.split,r.asserted].setdefault(r.group,set()).add(r.pin)
        patterns={}
        for f,groups in support.items():
            a,b=groups["fit",False],groups["cal",False]
            if len(a)>=2 and len(b)>=2 and not groups["fit",True] and not groups["cal",True]:
                # All matching independent witnesses, not a fabricated verdict.
                patterns[f]=tuple(sorted({p for g in (a,b) for ps in g.values() for p in ps}))
        self._patterns=patterns
        self.pin=digest(["hmce2:scope:v1",sorted(r.pin for r in rows),patterns])

    @property
    def patterns(self):
        return tuple(sorted(self._patterns))

    def veto(self,raw):
        raw_check(raw)
        return tuple((f,self._patterns[f]) for f in sorted(lexical(raw)&self._patterns.keys()))

    def apply(self,atlas,raw):
        """Return a separate proposal and a receipt; atlas itself is unchanged."""
        original=atlas.profile(raw);units=[];vetoes=[]
        for unit in original.units:
            evidence=self.veto(raw[unit.start:unit.end])
            vetoes.append(evidence)
            if evidence:
                # The scope signal never converts positive to negative. Preserve
                # explicit conflicts; unknown stays unknown. Raw model scores and
                # evidence remain in the original profile for diagnostics.
                cells=tuple(replace(c,status="scope_withheld") if c.sign else c for c in unit.cells)
                unit=replace(unit,cells=cells)
            units.append(unit)
        return {"source_profile":original,"scoped_profile":replace(original,units=tuple(units),
                    atlas_pin=digest([original.atlas_pin,self.pin])),
                "scope_pin":self.pin,"vetoes":tuple(vetoes),"authority":False,"execution_permitted":False}

    def current(self,atlas,raw,receipt):
        return receipt==self.apply(atlas,raw)
