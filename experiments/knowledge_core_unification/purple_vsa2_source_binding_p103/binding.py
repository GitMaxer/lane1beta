"""Source-pair transposition discovery and distributed role involution."""
from dataclasses import dataclass
from hashlib import sha256, shake_256
import numpy as np

MAX_TOKENS = 512
MAX_PAIRS = 128
MAX_ROWS = 4096

def token_ids(value, *, empty=False):
    """Strict bounded BPE input; no numeric coercion or unbounded iterators."""
    if (type(value) not in (tuple, list) or not (0 if empty else 1) <= len(value) <= MAX_TOKENS
            or any(type(i) is not int or not 0 <= i <= 50256 for i in value)):
        raise ValueError("bounded exact integer BPE tokens required")
    return tuple(value)

def _width_seed(width, seed):
    if type(width) is not int or width not in (32,64,128,256,512) or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("bounded width/seed required")

def _pairs(pairs):
    if type(pairs) not in (tuple,list) or not 1 <= len(pairs) <= MAX_PAIRS:
        raise ValueError("bounded witness batch required")
    if any(type(p) not in (tuple,list) or len(p)!=2 for p in pairs):
        raise ValueError("paired witness required")
    return tuple((token_ids(x),token_ids(y)) for x,y in pairs)


def transposition(x,y):
    """Unique minimal differing interval consisting of left, bridge, right."""
    x,y=token_ids(x),token_ids(y)
    if len(x)!=len(y) or x==y:return None
    a=next(i for i,(l,r) in enumerate(zip(x,y)) if l!=r)
    d=len(x)-next(i for i,(l,r) in enumerate(zip(reversed(x),reversed(y))) if l!=r)
    matches=[(a,b,c,d) for b in range(a+1,d-1) for c in range(b+1,d)
             if x[:a]+x[c:d]+x[b:c]+x[a:b]+x[d:]==y]
    return matches[0] if len(matches)==1 else None


@dataclass(frozen=True)
class Parse:
    prefix: tuple
    left: tuple
    bridge: tuple
    right: tuple
    suffix: tuple

    def __post_init__(self):
        parts=(self.prefix,self.left,self.bridge,self.right,self.suffix)
        if any(type(v) is not tuple for v in parts) or sum(map(len,parts))>MAX_TOKENS:
            raise ValueError("bounded immutable parse required")
        for i,v in enumerate(parts): token_ids(v,empty=i in (0,4))

    def swap(self):
        return self.prefix+self.right+self.bridge+self.left+self.suffix


@dataclass(frozen=True)
class Schema:
    prefixes: tuple
    suffixes: tuple
    bridge_ends: tuple
    bridge_lengths: tuple
    span_lengths: tuple
    known_bridges: tuple

    def __post_init__(self):
        for rows in (self.prefixes,self.suffixes,self.known_bridges):
            if type(rows) is not tuple or not 1<=len(rows)<=MAX_PAIRS or any(type(v) is not tuple for v in rows):
                raise ValueError("bounded immutable learned forms required")
            for v in rows:token_ids(v)
        token_ids(self.bridge_ends)
        if type(self.bridge_ends) is not tuple:
            raise ValueError("immutable bridge ends required")
        for lengths in (self.bridge_lengths,self.span_lengths):
            if type(lengths) is not tuple or not 1<=len(lengths)<=MAX_PAIRS or any(type(v) is not int or not 1<=v<=MAX_TOKENS for v in lengths):
                raise ValueError("bounded immutable learned lengths required")

    def parse(self,tokens,*,strict=True, initial=False,memory=None,hardened=True):
        """Learned shape gates only. Context novelty is not semantic evidence."""
        if any(type(v) is not bool for v in (strict,initial,hardened)) or (memory is not None and type(memory) is not SpanMemory):
            raise ValueError("explicit parse policy required")
        x=token_ids(tokens)
        lengths=tuple(map(len,self.prefixes))
        candidates=set()
        possible_intervals=set()
        # Search possible event starts. The actual preceding boundary token
        # and a known delimiter prevent arbitrary subsequence matches.
        for a in range(1,len(x)-2):
            permitted_start = a in lengths or x[a-1] in {p[-1] for p in self.prefixes if p}
            if not permitted_start and not hardened:continue
            for n in self.span_lengths:
                b=a+n
                for m in self.bridge_lengths:
                    c=b+m
                    if c>=len(x) or x[c-1] not in self.bridge_ends:continue
                    for k in self.span_lengths:
                        d=c+k
                        if d>=len(x) or x[d] not in {s[0] for s in self.suffixes if s}:continue
                        candidate=Parse(x[:a],x[a:b],x[b:c],x[c:d],x[d:])
                        if candidate.left==candidate.right:continue
                        possible_intervals.add((a,d,candidate.bridge))
                        if permitted_start:candidates.add(candidate)
        # Even if one candidate satisfies strict syntax, do not hide another
        # event in the same source. Reject before filtering exact templates.
        if initial:
            if len(candidates)!=1:return None
            p=next(iter(candidates))
            if strict and (p.prefix not in self.prefixes or p.suffix not in self.suffixes):return None
            return p
        span_intervals=[(len(p.prefix),len(x)-len(p.suffix))
                        for p in candidates
                        if p.prefix and p.prefix[-1] in {v[-1] for v in self.prefixes}]
        if any(b<=c or d<=a for a,b in span_intervals for c,d in span_intervals):
            return None
        if hardened and any((b<=c or d<=a) and
                (u==v or (u in self.known_bridges and v in self.known_bridges))
                for a,b,u in possible_intervals for c,d,v in possible_intervals):
            return None
        framed={p for p in candidates if p.prefix in self.prefixes and p.suffix in self.suffixes}
        if len(framed)==1:return next(iter(framed))
        if framed or strict:return None
        if memory is not None:
            known={p for p in candidates if memory.known(p.left) and memory.known(p.right)}
            if len(known)==1:return next(iter(known))
            if hardened:return None
        if hardened or len(candidates)!=1:return None
        return next(iter(candidates))


def learn(pairs):
    pieces=[]
    for x,y in _pairs(pairs):
        r=transposition(x,y)
        if r is None:return None
        a,b,c,d=r
        if not (a>0 and d<len(x)):return None
        pieces.append(Parse(x[:a],x[a:b],x[b:c],x[c:d],x[d:]))
    if not pieces:return None
    unique=lambda xs:tuple(sorted(set(xs)))
    return Schema(unique(p.prefix for p in pieces),unique(p.suffix for p in pieces),
                  unique(p.bridge[-1] for p in pieces),unique(len(p.bridge) for p in pieces),
                  unique(n for p in pieces for n in (len(p.left),len(p.right))),
                  unique(p.bridge for p in pieces))


def bipolar(key,width):
    if type(width) is not int or width not in (32,64,128,256,512):raise ValueError("bounded width")
    bits=np.unpackbits(np.frombuffer(shake_256(repr(key).encode()).digest((width+7)//8),dtype=np.uint8))[:width]
    return 1.-2.*bits


def sequence(ids,width,seed):
    """Ordered token binding via token and relative ordinal bipolar codes."""
    ids=token_ids(ids);_width_seed(width,seed)
    z=sum(bipolar(("token",seed,t),width)*
          bipolar(("position",seed,i),width) for i,t in enumerate(ids))
    return z/np.sqrt(len(ids)*width)


def role(width,seed):
    _width_seed(width,seed)
    return bipolar(("role-swap",seed),width)


def encode_pair(p,width,seed,kind="distributed"):
    if type(p) is not Parse:raise ValueError("typed Parse required")
    _width_seed(width,seed)
    a,b=sequence(p.left,width,seed),sequence(p.right,width,seed)
    h=bipolar(("context",seed,p.prefix,p.bridge,p.suffix),width)
    if kind=="distributed":return h*(a+role(width,seed)*b)
    if kind=="bag":return h*(a+b)
    if kind=="flat":return np.concatenate([h*a,h*b])
    raise ValueError("unknown representation")


def swap(v,width,seed,kind="distributed"):
    _width_seed(width,seed)
    v=np.asarray(v)
    if kind not in ("distributed","bag","flat") or v.dtype.kind!="f" or v.shape!=((2*width if kind=="flat" else width),) or not np.isfinite(v).all():
        raise ValueError("finite role vector required")
    if kind=="distributed":return role(width,seed)*v
    if kind=="bag":return v.copy()
    if kind=="flat":return np.concatenate([v[width:],v[:width]])
    raise ValueError("unknown representation")

@dataclass(frozen=True)
class SpanMemory:
    """Boundary anchors only; immutable observed-family receipts, no answers."""
    # (span digest, source family). Store neither output token nor target.
    evidence: tuple = ()
    pair_digests: tuple = ()

    def __post_init__(self):
        def hex64(x):return type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)
        if type(self.evidence) is not tuple or len(self.evidence)>MAX_ROWS or any(type(v) is not tuple or len(v)!=2 or not hex64(v[0]) or type(v[1]) is not str or not 1<=len(v[1])<=256 for v in self.evidence):
            raise ValueError("bounded immutable span witnesses required")
        if type(self.pair_digests) is not tuple or len(self.pair_digests)>MAX_ROWS or any(not hex64(v) for v in self.pair_digests):
            raise ValueError("bounded immutable source pins required")

    @staticmethod
    def _span(ids):
        return sha256(repr(token_ids(ids)).encode()).hexdigest()

    def known(self,ids):
        return any(h == self._span(ids) for h,_ in self.evidence)

    @property
    def digest(self):
        return sha256(repr((self.evidence,self.pair_digests)).encode()).hexdigest()

    def acquire(self, schema, pairs, family):
        # A caller-supplied family is not authentication. Each acquisition
        # must itself have an exact verified paired structural observation.
        if type(schema) is not Schema or type(family) is not str or not 1 <= len(family) <= 256 or any(g==family for _,g in self.evidence):
            raise ValueError("new observed family required")
        found=set()
        receipts=set()
        for x,y in _pairs(pairs):
            receipt=sha256(repr(tuple(sorted((tuple(x),tuple(y))))).encode()).hexdigest()
            if receipt in receipts or receipt in self.pair_digests:raise ValueError("duplicate source pair")
            receipts.add(receipt)
            p=schema.parse(x,strict=True)
            q=schema.parse(y,strict=True)
            if p is None or q is None or p.swap()!=tuple(y) or q.swap()!=tuple(x):
                raise ValueError("unqualified structural witness")
            found.update((self._span(p.left),self._span(p.right)))
        if not found or len(self.evidence)+len(found)>MAX_ROWS or len(self.pair_digests)+len(receipts)>MAX_ROWS:raise ValueError("witness budget")
        return SpanMemory(tuple(sorted(set(self.evidence)|{(h,family) for h in found})),
                          tuple(sorted(set(self.pair_digests)|receipts)))
