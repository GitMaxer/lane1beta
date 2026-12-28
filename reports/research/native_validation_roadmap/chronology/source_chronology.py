"""Detached level-two signed area for actual observed chronological vectors.

The source lift treats supplied vectors as declared cumulative increments;
state differences are a separate operation over consecutive observed states.
No native imports, time interpolation, decoder, teacher, or runtime writer.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Sequence
import numpy as np

MAX_WIDTH=512
MAX_TICKS=4096


def _integer(i):
    return type(i) is int and i>=0


def _vector(x,width):
    a=np.asarray(x)
    if a.ndim!=1 or a.shape!=(width,) or a.dtype.kind not in "fiu":
        raise ValueError("invalid real vector shape or dtype")
    a=np.array(a,dtype=np.float64,copy=True)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite observed vector")
    return a


def _width(d):
    if type(d) is not int or not 1<=d<=MAX_WIDTH:
        raise ValueError("bounded positive native width")
    return d


@dataclass(frozen=True)
class Row:
    tick:int
    source:str
    vector:object


@dataclass(frozen=True)
class Path:
    first:int
    last:int
    steps:int
    total:np.ndarray
    area:np.ndarray
    variation:float
    kind:str


def _wedge(a,b):
    if a.shape!=b.shape:
        raise ValueError("wedge geometry")
    ii,jj=np.triu_indices(len(a),k=1)
    return a[ii]*b[jj]-a[jj]*b[ii]


def _norm(a):
    m=float(np.max(np.abs(a))) if len(a) else 0.
    if m==0.:return 0.
    n=m*float(np.linalg.norm(a/m))
    if not math.isfinite(n):raise ValueError('nonfinite norm')
    return n


def _digest(a):
    return hashlib.sha256(np.asarray(a,dtype="<f8").tobytes()).hexdigest()


def path(steps:Sequence[tuple[int,object]],width:int,kind="source_increment"):
    """Build one consecutive group-per-tick path. No chronological repair."""
    width=_width(width)
    if kind not in {"source_increment","state_difference","detached_control"}:
        raise ValueError("unknown path semantics")
    steps=list(steps)
    if not 1<=len(steps)<=MAX_TICKS:
        raise ValueError("nonempty bounded observed segment required")
    s=np.zeros(width,np.float64);a=np.zeros(width*(width-1)//2,np.float64)
    tv=0.;last=None;first=steps[0][0]
    with np.errstate(over="raise",invalid="raise"):
        for t,x in steps:
            if not _integer(t) or (last is not None and t!=last+1):
                raise ValueError("physical chronology gap/order/duplicate")
            v=_vector(x,width)
            a+=_wedge(s,v)  # signed twice-area using prefix BEFORE increment
            s+=v
            tv+=_norm(v)
            last=t
    if not np.isfinite(s).all() or not np.isfinite(a).all() or not math.isfinite(tv):
        raise ValueError("nonfinite derived result")
    s.setflags(write=False);a.setflags(write=False)
    return Path(first,last,len(steps),s,a,tv,kind)


def merge(u:Path,v:Path):
    """Chen concatenation of consecutive *different ticks*, not intratick split."""
    if (u.kind!=v.kind or u.total.shape!=v.total.shape or u.steps<1 or v.steps<1
        or u.last+1!=v.first or u.steps+v.steps>MAX_TICKS):
        raise ValueError("incompatible/nonconsecutive paths")
    with np.errstate(over="raise",invalid="raise"):
        s=u.total+v.total
        a=u.area+v.area+_wedge(u.total,v.total)
        tv=u.variation+v.variation
    if not np.isfinite(s).all() or not np.isfinite(a).all() or not math.isfinite(tv):
        raise ValueError("nonfinite merge")
    s.setflags(write=False);a.setflags(write=False)
    return Path(u.first,v.last,u.steps+v.steps,s,a,tv,u.kind)


def grouped(rows,coverage,width):
    """Same-tick source bundle -> one simultaneous vector.

    Coverage is an explicitly ordered consecutive sequence (tick, observed).
    Missing rows for declared observed tick refuse; explicit observed zero is
    valid. Missing ticks are represented only as observed=False (no data).
    Canonical source-ID sort is numerical summation order for simultaneous
    grouping, NOT a chronological path order; no intra-tick wedge.
    """
    width=_width(width)
    cov=list(coverage)
    if not 1<=len(cov)<=MAX_TICKS:
        raise ValueError("bounded explicit coverage required")
    ticks=[];status={}
    for tick,obs in cov:
        if not _integer(tick) or type(obs)is not bool or (ticks and tick!=ticks[-1]+1):
            raise ValueError("coverage must be consecutive in declared physical order")
        ticks.append(tick);status[tick]=obs
    entries={t:{} for t in ticks};prior=None
    for row in rows:
        if not isinstance(row,Row) or not _integer(row.tick) or type(row.source)is not str or not row.source:
            raise ValueError("invalid observed source receipt")
        if row.tick not in status or not status[row.tick]:
            raise ValueError("row outside observed coverage")
        if prior is not None and row.tick<prior:raise ValueError("out-of-order physical rows")
        if row.source in entries[row.tick]:raise ValueError("duplicate source within physical tick")
        entries[row.tick][row.source]=_vector(row.vector,width);prior=row.tick
    beats=[]
    with np.errstate(over="raise",invalid="raise"):
        for tick in ticks:
            if not status[tick]:
                beats.append((tick,None));continue
            if not entries[tick]:raise ValueError("observed tick has no source evidence")
            v=np.zeros(width,np.float64)
            for source_id in sorted(entries[tick]):
                v+=entries[tick][source_id]
            if not np.isfinite(v).all():raise ValueError("nonfinite simultaneous sum")
            beats.append((tick,v))
    return beats


def _segments(beats):
    segments=[];current=[]
    for tick,v in beats:
        if v is None:
            if current:segments.append(current);current=[]
        else:
            current.append((tick,v))
    if current:segments.append(current)
    return segments


def source_lift(rows,coverage,width):
    beats=grouped(rows,coverage,width)
    parts=[path(seg,width,"source_increment") for seg in _segments(beats)]
    complete=all(v is not None for t,v in beats)
    return dict(observed=sum(v is not None for t,v in beats),expected=len(beats),
                complete=complete,segments=parts,whole=parts[0] if complete else None,
                reason=None if complete else "incomplete_physical_coverage_no_cross_gap_area")


def state_differences(rows,coverage,width):
    """One named observed state per tick, never sum several state samples.

    First state of each contiguous segment is anchor; differences begin on
    next physical tick. No fabricated zero initial state or cross-gap delta.
    """
    rows=list(rows)
    if any(not isinstance(r,Row) for r in rows):
        raise ValueError("invalid state row")
    if len({r.source for r in rows})>1:
        raise ValueError("state path requires a single consistent owner/channel")
    if len({r.tick for r in rows})!=len(rows):
        raise ValueError("state path requires one actual state per tick")
    beats=grouped(rows,coverage,width)
    parts=[]
    for seg in _segments(beats):
        if len(seg)>1:
            with np.errstate(over="raise",invalid="raise"):
                diffs=[(t,x-y) for (_,y),(t,x) in zip(seg,seg[1:])]
            parts.append(path(diffs,width,"state_difference"))
    complete=all(v is not None for _,v in beats)
    whole=parts[0] if complete and len(parts)==1 else None
    return dict(observed=sum(v is not None for _,v in beats),expected=len(beats),
                complete=complete,difference_count=sum(s.steps for s in parts),
                segments=parts,whole=whole,
                reason=(None if whole else "incomplete_or_no_consecutive_state_difference"))


def algebra_controls(increments):
    """Detached reversal, splitting, equal-sum repetition. Not native trials."""
    x=np.asarray(increments,dtype=np.float64)
    if x.ndim!=2 or len(x)<2:
        raise ValueError("at least two declared increments")
    width=_width(x.shape[1]);n=len(x)
    ordinary=path(list(enumerate(x)),width,"detached_control")
    reverse=path(list(enumerate(x[::-1])),width,"detached_control")
    left=path(list(enumerate(x[:n//2])),width,"detached_control")
    right=path([(i,x[i]) for i in range(n//2,n)],width,"detached_control")
    merged=merge(left,right)
    repeated=path(list(enumerate(np.repeat(x.mean(0,keepdims=True),n,axis=0))),width,"detached_control")
    # FP64 arithmetic order changes can round; identities are mathematical,
    # use a tight scale-dependent measured residual rather than byte claims.
    return dict(reverse_total_error=float(np.linalg.norm(reverse.total-ordinary.total)),
                reverse_area_sign_error=float(np.linalg.norm(reverse.area+ordinary.area)),
                split_merge_total_error=float(np.linalg.norm(merged.total-ordinary.total)),
                split_merge_area_error=float(np.linalg.norm(merged.area-ordinary.area)),
                repeated_aggregate_sum_error=float(np.linalg.norm(repeated.total-ordinary.total)),
                repeated_aggregate_area_norm=float(np.linalg.norm(repeated.area)),
                ordinary_variation=ordinary.variation,repeated_variation=repeated.variation)


def describe(q):
    """Report observed path summaries; signed entries chosen independent of labels."""
    p=q["whole"]
    ans={k:q[k] for k in q if k not in ("whole","segments")}
    ans["observed_segments"]=[dict(first=s.first,last=s.last,steps=s.steps,area_norm=_norm(s.area)) for s in q["segments"]]
    if p is None:
        ans["summary"]=None;return ans
    norm=_norm(p.area);tv=p.variation
    ii,jj=np.triu_indices(len(p.total),k=1)
    n=min(3,len(p.area));idx=np.argsort(-np.abs(p.area),kind="stable")[:n]
    ans["summary"]=dict(first=p.first,last=p.last,steps=p.steps,kind=p.kind,
                        width=len(p.total),sum_vector=p.total.tolist(),
                        sum_sha256=_digest(p.total),sum_norm=_norm(p.total),
                        area_sha256=_digest(p.area),area_norm=norm,total_variation=tv,
                        normalized_area=norm/tv/tv if tv>0 else None,
                        signed_largest_entries=[[int(ii[i]),int(jj[i]),float(p.area[i])] for i in idx])
    return ans

