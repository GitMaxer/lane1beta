"""Bounded, prompt-only research interventions at native CA3/decoder seams.

Position indices are *not* grammatical labels. The terminal question trace
is not an entity resolver. Neither mechanism receives targets or scores.
"""
from __future__ import annotations
from dataclasses import dataclass
import math,re

ARMS=('stock','order','query','joint','early_query')
GAIN=.25
DIM=64


def terminal_question(prompt: str) -> str | None:
    """Last explicitly separated interrogative sentence; no lexical parser.

    No special cases for names, answers, predicate terms or test prompts.
    No standalone-question intervention, no guessed implicit boundary.
    """
    if not isinstance(prompt,str):raise TypeError('prompt must be text')
    p=prompt.strip()
    if not p.endswith('?'):return None
    cuts=list(re.finditer(r'[.!?;]\s+',p))
    if not cuts:return None
    suffix=p[cuts[-1].end():].strip()
    return suffix if suffix[:-1].strip() else None


def vec(v):
    if not isinstance(v,tuple) or len(v)!=DIM or any(type(x) not in (int,float) or not math.isfinite(x) for x in v):
        raise ValueError('expected finite native 64-vector')
    return v


def mag(v):return math.hypot(*v)
def unit(v):
    v=vec(v);n=mag(v)
    if not n>1e-12:raise ValueError('zero native direction')
    return tuple(x/n for x in v)


def trace(token_vectors):
    """Bounded position-weighted mean of actual native token vectors.

    All BPE positions count, including short names. No type labels or
    trajectory-dependent learned target. This is a question cue, not binding
    the meaning of a described fact to the correct answer.
    """
    if not isinstance(token_vectors,tuple) or not 1<=len(token_vectors)<=256:
        raise ValueError('invalid bounded question token sequence')
    u=tuple(unit(v) for v in token_vectors);n=len(u)
    weights=tuple(1.+.15*i/max(1,n-1) for i in range(n))
    return unit(tuple(math.fsum(w*v[j] for w,v in zip(weights,u)) for j in range(DIM)))


def ordered(poles):
    """Odd signed position moment, normalized by total absolute coefficients.

    For two poles, (unit(p0)-unit(p1))/2. Invariant to positive pole scale;
    swapping the two reverses the residual, unlike the native sum.
    """
    if not isinstance(poles,tuple) or not 2<=len(poles)<=8:raise ValueError('expected bounded multipole list')
    u=tuple(unit(v) for v in poles);n=len(u)
    coeff=tuple(1.-2.*i/(n-1) for i in range(n));den=math.fsum(abs(c) for c in coeff)
    return tuple(math.fsum(c*v[j] for c,v in zip(coeff,u))/den for j in range(DIM))


@dataclass(frozen=True)
class Blend:
    vector:tuple
    applied:bool
    residual_norm:float
    base_cosine:float
    reason:str


def blend(base,terms):
    """Each fixed-gain tangent term has norm <= GAIN; preserve base norm.

    Terms are not independently renormalized after projection. This avoids
    amplifying an almost-zero difference. No learned projection or RNG.
    """
    b=vec(base);u=unit(b)
    if not isinstance(terms,tuple) or len(terms)>2:raise ValueError('invalid intervention terms')
    if not terms:return Blend(b,False,0.,1.,'no_enabled_term')
    tangents=[]
    for t in terms:
        t=vec(t);n=mag(t)
        if n>1.+1e-9:raise ValueError('unbounded term')
        d=math.fsum(x*y for x,y in zip(t,u))
        tangents.append(tuple(x-d*y for x,y in zip(t,u)))
    delta=tuple(GAIN*math.fsum(t[j] for t in tangents) for j in range(DIM));n=mag(delta)
    if n<=1e-12:return Blend(b,False,n,1.,'parallel_or_cancelled')
    if n>GAIN*len(terms)+1e-9:raise ValueError('tangent budget exceeded')
    out=unit(tuple(x+y for x,y in zip(u,delta)));norm=mag(b)
    return Blend(tuple(x*norm for x in out),True,n,math.fsum(x*y for x,y in zip(u,out)),'bounded_tangent')


def decoder_blend(base,poles,question,arm):
    """Late aggregation only; other arms retain the exact native value."""
    if arm not in ARMS:raise ValueError('unknown arm')
    vec(base)
    if not isinstance(poles,tuple) or not 1<=len(poles)<=8:raise ValueError('invalid pole list')
    if len(poles)==1 or arm in ('stock','early_query'):
        return Blend(base,False,0.,1.,'single_pole' if len(poles)==1 else 'native_aggregation')
    if question is not None:vec(question)
    terms=(() if arm=='query' else (ordered(poles),)) + (() if arm=='order' or question is None else (question,))
    return blend(base,terms)


def prepare_blends(poles,question,arm):
    """Early query cue AFTER native pole selection, BEFORE preparation ticks."""
    if arm not in ARMS:raise ValueError('unknown arm')
    if not isinstance(poles,tuple) or not 1<=len(poles)<=8:raise ValueError('invalid pole list')
    if arm!='early_query' or len(poles)==1 or question is None:
        return tuple(Blend(vec(p),False,0.,1.,'single_pole' if len(poles)==1 else 'native_preparation') for p in poles)
    return tuple(blend(p,(question,)) for p in poles)
