"""Opt-in immutable compatibility graph with exact transpose validation.

Same structural invariants as original CompatibilityGraph, distinct frozen
type. It does NOT bypass validation: explicit row/ID checks plus exact
positive and forbidden matrix transposition replace only directed-edge
symmetry scans. Metered entrypoints precharge the full independent
constructor including padding, masks, swaps and comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass

try:
    from .operators import CompatibilityGraph,MAX_VERTICES
    from .graph_builder import _Build,_Budget,_Refuse,BuildReceipt
except ImportError:
    from operators import CompatibilityGraph,MAX_VERTICES
    from graph_builder import _Build,_Budget,_Refuse,BuildReceipt


def _padded(n):
    return 0 if n==0 else 1<<(n-1).bit_length()


def _masks(N):
    if not N:return ()
    full=(1<<N)-1
    patterns=[]
    s=1
    while s<N:
        low=(1<<s)-1
        span=2*s
        while span<N:
            low|=low<<span
            span*=2
        patterns.append((s,low,full^low))
        s*=2
    return tuple(patterns)


def _transpose_padded(rows,N,patterns):
    a=[0]*N
    a[:len(rows)]=rows
    for s,low,high in patterns:
        for block in range(0,N,2*s):
            for offset in range(s):
                i=block+offset;j=i+s
                x,y=a[i],a[j]
                # Exchange the row-index bit s with column-index bit s.
                # Equal-bit quadrants stay; unequal-bit quadrants exchange.
                a[i]=(x&low)|((y&low)<<s)
                a[j]=((x&high)>>s)|(y&high)
    return a


def transpose_rows(rows: tuple[int,...])->tuple[int,...]:
    """Standalone bounded exact transpose (unmetered helper for tests).

    Validate shape and row bounds before padded computation. Production
    budgeted graph building must use the entrypoints below.
    """
    if type(rows) is not tuple or len(rows)>MAX_VERTICES:raise ValueError("matrix shape")
    n=len(rows)
    if any(type(r) is not int or r<0 or r.bit_length()>n for r in rows):
        raise ValueError("matrix row range")
    N=_padded(n)
    out=_transpose_padded(rows,N,_masks(N))
    if any(out[n:]):raise AssertionError("transpose padding")
    return tuple(out[:n])


@dataclass(frozen=True)
class TransposeCompatibilityGraph(CompatibilityGraph):
    """Fully validated frozen opt-in subclass; all original structural invariants.

    Base dataclass fields are unchanged. Equality across base/subclass types
    is intentionally not claimed; use field parity. Prior operators consume
    the immutable graph interface and isinstance CompatibilityGraph.
    """
    def __post_init__(self):
        # Same original shape, ID and row validation conditions; replace
        # only symmetry check with exact matrix transpose.
        if not (isinstance(self.ids,tuple) and isinstance(self.rows,tuple)
                and isinstance(self.forbidden,tuple)):
            raise ValueError("immutable tuples required")
        n=len(self.ids)
        if n>MAX_VERTICES or len(self.rows)!=n or len(self.forbidden)!=n:
            raise ValueError("invalid graph size")
        if any(not isinstance(x,str) or not x for x in self.ids) or len(set(self.ids))!=n:
            raise ValueError("unique nonempty fact ids required")
        limit=(1<<n)-1
        for i,(row,forbidden) in enumerate(zip(self.rows,self.forbidden)):
            # Use bit_length first for arbitrary malformed oversized masks,
            # equivalent to previous width check but bounded on bad input.
            if (type(row) is not int or type(forbidden) is not int
                    or row<0 or forbidden<0 or row.bit_length()>n or forbidden.bit_length()>n
                    or (row|forbidden)&~limit or (row|forbidden)&(1<<i) or row&forbidden):
                raise ValueError("invalid compatibility/forbidden adjacency")
        N=_padded(n);patterns=_masks(N)
        for label,rows in (("compatibility",self.rows),("forbidden pair",self.forbidden)):
            transposed=_transpose_padded(rows,N,patterns)
            for i,value in enumerate(transposed):
                if value!=(rows[i] if i<n else 0):
                    raise ValueError("asymmetric "+label)


@dataclass(frozen=True)
class TransposeSchedule:
    n: int
    padded_size: int
    schedule_scalar: int
    row_words: int
    padded_words: int
    base_scalar: int
    base_bitops: int
    mask_scalar: int
    mask_bitops: int
    transpose_scalar: int
    transpose_bitops: int

    @property
    def total(self):
        return (self.schedule_scalar+self.base_scalar+self.base_bitops*self.row_words+
                self.mask_scalar+self.mask_bitops*self.padded_words+
                self.transpose_scalar+self.transpose_bitops*self.padded_words)


def transpose_constructor_schedule(n:int)->TransposeSchedule:
    """Full precharge; same shape/ID/row convention, padded operation width.

    One extra scalar per row mask bit_length check relative to old
    conservative schedule, two row masks per vertex. Mask generation is
    shared across positive and forbidden matrices but never cached.
    Each matrix includes N zero allocation + n copied rows; per pair
    eight bitwise operations plus scalar loop/index/read/write block;
    final comparison of all N rows including padding. Invalid asymmetric
    inputs may fail earlier but entire bounded validation was prepaid.
    """
    if type(n) is not int or not 0<=n<=MAX_VERTICES:raise ValueError("n")
    N=_padded(n)
    w=max(1,(n+63)//64);W=max(1,(N+63)//64)
    base_scalar=10+13*n
    base_bitops=1+9*n
    # Closed-form counts: h stages; total mask expansion repeats
    # h(h-1)/2; block counts sum N-1; fixed N/2 pairs per stage.
    h=N.bit_length()-1 if N else 0
    repeats=h*(h-1)//2
    ms=2+7*h+3*repeats
    mb=(2 if N else 0)+3*h+2*repeats
    pair_scalar=3*h+(N-1 if N else 0)+5*N*h
    pair_bits=4*N*h
    # Both matrices (allocation, row copy, pair loops, full padded compare).
    ts=2*(3+N+n+pair_scalar+2*N)
    tb=2*(pair_bits+N)
    return TransposeSchedule(n,N,12,w,W,base_scalar,base_bitops,ms,mb,ts,tb)


def _transpose_build(ids,budget,input_fn):
    b=_Build(ids,budget);graph=None
    try:
        rows,forbid=input_fn(b)
        before=b.work
        # Precharge constant closed-form schedule calculation itself.
        b.pay(12)
        schedule=transpose_constructor_schedule(b.n)
        # Prepaid full padded schedule, as scalar total after explicit
        # row-vs-padded word weighting (no hidden width assumption).
        b.pay(schedule.total-schedule.schedule_scalar)
        b.constructor_work=b.work-before
        try:graph=TransposeCompatibilityGraph(b.ids,rows,forbid)
        except ValueError as exc:raise _Refuse("transpose_validation:"+str(exc)) from exc
        status="built";reason="transpose_structural_graph"
    except _Budget:
        status="budget_exhausted";reason="build_budget"
    except _Refuse as exc:
        status="refused";reason=str(exc)
    return BuildReceipt(status,reason,graph,b.work,budget,b.constructor_work,
                        b.positive,b.negative,b.unknown(),b.covered and status=="built")


def build_transpose_from_pair_receipts(ids,receipts,*,budget:int,receipt_type=None)->BuildReceipt:
    """Same complete receipt ingestion, independent transpose constructor."""
    return _transpose_build(ids,budget,lambda b:b.receipts(receipts,receipt_type))


def build_transpose_from_explicit_pairs(ids,compatible_pairs,forbidden_pairs,*,budget:int)->BuildReceipt:
    """Same classified edge ingestion, independent transpose constructor."""
    return _transpose_build(ids,budget,lambda b:b.explicit(compatible_pairs,forbidden_pairs))


def build_transpose_from_masks(ids,rows,forbidden,*,budget:int)->BuildReceipt:
    """Already supplied masks only; no hidden assembly/closure claim."""
    return _transpose_build(ids,budget,lambda b:b.direct(rows,forbidden))
