"""Research V649: learned same-clause coordination, independent of filler ID.

Contrast sets vary two input positions, learn invariant between-role connector
and immediate bracketing context. Semantic labels are input intent only,
never output labels. Explicit negative exclusion is not live conjunction.
Unsupported patterns decline; no answer/inference routing.
"""
from __future__ import annotations
from dataclasses import dataclass
from .native_contextual_role import _fingerprints

@dataclass(frozen=True)
class CoordinationForm:
    left:str
    connector:tuple[str,...]
    right:str

@dataclass(frozen=True)
class CoordinationMap:
    ambiguous:tuple[CoordinationForm,...]
    exclusion:tuple[CoordinationForm,...]

def fit_coordination(positive_forms,negative_forms):
    def fit(forms):
        if not 1<=len(forms)<=32:raise ValueError("bounded coordination contrast families required")
        found=[]
        for family in forms:
            if not 3<=len(family)<=64:raise ValueError("vary both input roles in contrast")
            seq=[_fingerprints(x) for x in family]
            if len({len(x) for x in seq})!=1:raise ValueError("unaligned input family")
            variable=[i for i,col in enumerate(zip(*seq,strict=True)) if len(set(col))>1]
            if len(variable)!=2:raise ValueError("exactly two independently varied input positions")
            a,b=variable
            if a<1 or b>=len(seq[0])-1 or not 1<=b-a-1<=8:raise ValueError("bounded connector and two-sided context required")
            # Full Cartesian variation is not necessary, but at least one
            # contrast changing either site independently is mandatory.
            pairs={(q[a],q[b]) for q in seq}
            if not any(x!=z and y==w for x,y in pairs for z,w in pairs) or not any(x==z and y!=w for x,y in pairs for z,w in pairs):
                raise ValueError("confounded role variation")
            found.append(CoordinationForm(seq[0][a-1],seq[0][a+1:b],seq[0][b+1]))
        return tuple(sorted(set(found),key=lambda z:(z.left,z.connector,z.right)))
    amb,neg=fit(positive_forms),fit(negative_forms)
    if set(amb)&set(neg):raise ValueError("ambiguous operator evidence")
    return CoordinationMap(amb,neg)

def locate_coordination(vectors,model,guard):
    if type(model) is not CoordinationMap:raise ValueError("invalid coordination map")
    tokens=_fingerprints(vectors)
    if not set(tokens)&set(guard.markers):
        return dict(status="context_declined",ambiguous_pairs=[],exclusion_pairs=[])
    def locate(forms):
        candidates=set()
        for f in forms:
            for a in range(1,len(tokens)-1):
                b=a+len(f.connector)+1
                if b+1<len(tokens) and tokens[a-1]==f.left and tokens[a+1:b]==f.connector and tokens[b+1]==f.right:
                    candidates.add((a,b))
        return sorted(candidates)
    amb,neg=locate(model.ambiguous),locate(model.exclusion)
    status="ambiguous" if amb and not neg else "exclusion" if neg and not amb else "unresolved"
    return dict(status=status,ambiguous_pairs=amb,exclusion_pairs=neg)
