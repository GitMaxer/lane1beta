"""Detached, bounded teacher-row arithmetic inspired by Deep V326/365/438.

Caller attests original observed rows and source coordinates. No native capture,
decoder, owner restore, authority, filesystem parser, or evidence of learning.
CPU FP32 rows, FP64 positive weights and dual solve; folded output is storage,
not a replacement for raw native scoring. Archive is immutable data only.
"""
from dataclasses import dataclass
import hashlib
import math
import re
import struct
import threading

import numpy as np
import torch

_MAX_ROWS = 1024
_MAX_WIDTH = 4096
_MAX_VOCAB = 50257
_MAX_IDS = 4096
_MAX_WORK = 64 << 20


def _digest(*parts):
    h = hashlib.sha256(b"lane.weighted_source_rows.v1\0")
    for p in parts:
        h.update(struct.pack("<Q", len(p)))
        h.update(p)
    return h.hexdigest()


def _sha(s):
    if type(s) is not str or re.fullmatch("[0-9a-f]{64}", s) is None:
        raise ValueError("expected exact SHA256")
    return s.encode("ascii")


def _name(s):
    if type(s) is not str or not 1 <= len(s) <= 128:
        raise ValueError("invalid bounded source identity")
    return s.encode("utf8")


def _ints(v):
    return np.asarray(v, dtype="<i8").tobytes()


def _tensor(t, dtype, shape):
    if (type(t) is not torch.Tensor or t.device.type != "cpu" or
            t.layout != torch.strided or t.dtype != dtype or t.shape != shape):
        raise ValueError("invalid source tensor geometry")


@dataclass(frozen=True)
class SourceRows:
    case_id: str
    source_sha256: str
    coordinates: str
    scope: str
    rows: int
    width: int
    features: bytes
    targets: bytes
    weights: bytes

    @property
    def receipt(self):
        return _digest(_name(self.case_id), _sha(self.source_sha256),
                       _sha(self.coordinates), _sha(self.scope), _ints((self.rows, self.width)),
                       self.features, self.targets, self.weights)


def capture_rows(case_id, source_sha256, coordinates, scope, x, y, w):
    """Snapshot explicitly supplied observations; no physical attestation."""
    _name(case_id); _sha(source_sha256); _sha(coordinates); _sha(scope)
    if type(x) is not torch.Tensor or x.ndim != 2:
        raise ValueError("expected observed feature matrix")
    n, d = x.shape
    if not (1 <= n <= _MAX_ROWS and 1 <= d <= _MAX_WIDTH):
        raise ValueError("source geometry budget")
    _tensor(x, torch.float32, (n, d))
    _tensor(y, torch.int64, (n,))
    _tensor(w, torch.float64, (n,))
    if (not bool(torch.isfinite(x).all() and torch.isfinite(w).all() and
                 (w > 0).all() and (x != 0).any(1).all())):
        raise ValueError("nonfinite, empty or nonpositive observation")
    return SourceRows(case_id, source_sha256, coordinates, scope, n, d,
                      x.detach().contiguous().numpy().astype("<f4", copy=False).tobytes(),
                      y.detach().contiguous().numpy().astype("<i8", copy=False).tobytes(),
                      w.detach().contiguous().numpy().astype("<f8", copy=False).tobytes())


def _rows(z):
    if (type(z) is not SourceRows or type(z.rows) is not int or
            type(z.width) is not int or not 1 <= z.rows <= _MAX_ROWS or
            not 1 <= z.width <= _MAX_WIDTH or
            any(type(v) is not bytes for v in (z.features, z.targets, z.weights)) or
            len(z.features) != z.rows*z.width*4 or
            len(z.targets) != z.rows*8 or len(z.weights) != z.rows*8):
        raise ValueError("invalid source row payload")
    x = torch.from_numpy(np.frombuffer(z.features, dtype="<f4").copy()).reshape(z.rows,z.width)
    y = torch.from_numpy(np.frombuffer(z.targets, dtype="<i8").copy())
    w = torch.from_numpy(np.frombuffer(z.weights, dtype="<f8").copy())
    if not bool(torch.isfinite(x).all() and (x != 0).any(1).all() and
                torch.isfinite(w).all() and (w > 0).all()):
        raise ValueError("invalid original observations")
    return x,y,w


@dataclass(frozen=True)
class SourceArchive:
    scope: str
    coordinates: str
    vocab: tuple
    width: int
    ridge: float
    version: int
    active: tuple
    used: tuple
    parent_sha256: str

    @property
    def receipt(self):
        return _digest(_sha(self.scope), _sha(self.coordinates), _ints(self.vocab),
                       _ints((self.width,self.version,len(self.active),len(self.used))), struct.pack("<d",self.ridge),
                       _sha(self.parent_sha256),
                       *(_sha(z.receipt) for z in self.active),
                       *(_name(k) for k in self.used))


@dataclass(frozen=True)
class FoldedRows:
    vocabulary: tuple
    support: tuple
    values: bytes
    common: bytes
    width: int
    source_sha256: str

    @property
    def receipt(self):
        return _digest(_ints(self.vocabulary), _ints(self.support),
                       _ints((self.width,)), self.values, self.common,
                       _sha(self.source_sha256))

    def materialize(self, *, max_bytes=_MAX_WORK):
        if type(max_bytes) is not int or not 0 < max_bytes <= _MAX_WORK:
            raise ValueError("invalid dense output budget")
        common, values = _folded(self)
        if self.width*len(self.vocabulary)*4 > max_bytes:
            raise ValueError("dense output budget")
        result = common[:,None].expand(-1,len(self.vocabulary)).clone()
        result[:,list(self.support)] = values
        return result


def _vocab(vocab):
    if (type(vocab) is not tuple or not 2 <= len(vocab) <= _MAX_VOCAB or
            any(type(t) is not int or not 0 <= t < 2**63 for t in vocab) or
            len(set(vocab)) != len(vocab)):
        raise ValueError("invalid ordered vocabulary")
    return vocab


def _folded(f):
    if (type(f) is not FoldedRows or type(f.width) is not int or
            not 1 <= f.width <= _MAX_WIDTH or type(f.support) is not tuple or
            not 1 <= len(f.support) <= _MAX_ROWS or
            any(type(k) is not int or not 0<=k<len(f.vocabulary) for k in f.support) or
            tuple(sorted(set(f.support))) != f.support or
            type(f.values) is not bytes or type(f.common) is not bytes or
            len(f.values)!=f.width*len(f.support)*4 or len(f.common)!=f.width*4):
        raise ValueError("invalid folded coordinates")
    _vocab(f.vocabulary)
    c=torch.from_numpy(np.frombuffer(f.common,dtype="<f4").copy())
    v=torch.from_numpy(np.frombuffer(f.values,dtype="<f4").copy()).reshape(f.width,len(f.support))
    if not bool(torch.isfinite(c).all() and torch.isfinite(v).all()):
        raise ValueError("nonfinite folded output")
    return c,v


def _validate(a):
    if (type(a) is not SourceArchive or type(a.width) is not int or
            not 1 <= a.width <= _MAX_WIDTH or type(a.version) is not int or
            not 0 <= a.version <= _MAX_IDS or type(a.ridge) is not float or
            not 1e-12 <= a.ridge <= 1e12 or
            type(a.used) is not tuple or type(a.active) is not tuple or
            len(a.used)>_MAX_IDS or len(a.active)>_MAX_ROWS):
        raise ValueError("invalid archive budget/geometry")
    _sha(a.scope); _sha(a.coordinates); _sha(a.parent_sha256); _vocab(a.vocab)
    if len(set(a.used)) != len(a.used) or a.used != tuple(sorted(a.used)):
        raise ValueError("invalid archive identity inventory")
    for k in a.used:
        _name(k)
    total=0; seen=set(); vocab=set(a.vocab)
    for z in a.active:
        if (type(z) is not SourceRows or z.case_id in seen or z.case_id not in a.used or
                z.width!=a.width or z.coordinates!=a.coordinates or z.scope!=a.scope or type(z.rows) is not int):
            raise ValueError("foreign/duplicate original source")
        total+=z.rows
        if not 1 <= total <= _MAX_ROWS:
            raise ValueError("row budget")
        _sha(z.source_sha256)
        x,y,w=_rows(z)
        if not set(y.tolist())<=vocab:
            raise ValueError("foreign target")
        seen.add(z.case_id)
    # Conservative tensor workspace bound, not process RSS.
    if 8*(4*total*total+4*total*a.width+3*total*min(total,len(a.vocab))) > _MAX_WORK:
        raise ValueError("dual solve workspace budget")
    return a


def _solve(a):
    if not a.active:
        raise ValueError("no original observations")
    chunks=[_rows(z) for z in a.active]
    x=torch.cat([v[0] for v in chunks]).double()
    y=torch.cat([v[1] for v in chunks])
    scale=torch.cat([v[2] for v in chunks]).sqrt()
    p=x*scale[:,None]; k=p@p.T; k.diagonal().add_(a.ridge)
    if not bool(torch.isfinite(k).all()):
        raise ValueError("nonfinite dual system")
    labels={v:i for i,v in enumerate(a.vocab)}
    label=torch.tensor([labels[t] for t in y.tolist()],dtype=torch.int64)
    support=torch.unique(label,sorted=True)
    rhs=(-scale[:,None]/len(a.vocab)).expand(-1,len(support)).clone()
    rhs[torch.arange(len(label)),torch.searchsorted(support,label)]+=scale
    try:
        factor=torch.linalg.cholesky(k)
        values=(p.T@torch.cholesky_solve(rhs,factor)).float()
        common=(p.T@torch.cholesky_solve((-scale/len(a.vocab))[:,None],factor))[:,0].float()
    except RuntimeError as exc:
        raise ValueError("unsupported dual system") from exc
    if not bool(torch.isfinite(values).all() and torch.isfinite(common).all()):
        raise ValueError("nonfinite folded solve")
    return FoldedRows(a.vocab,tuple(support.tolist()),values.contiguous().numpy().astype("<f4",copy=False).tobytes(),
                      common.contiguous().numpy().astype("<f4",copy=False).tobytes(),a.width,a.receipt)


class WeightedSourceLedger:
    """Single in-process revision head; no resume or native authority."""
    def __init__(self,scope,coordinates,vocab,width,*,ridge=.01):
        self._lock=threading.Lock()
        self._head=_validate(SourceArchive(scope,coordinates,vocab,width,ridge,0,(),(),"0"*64))

    def archive(self):
        return self._head

    def revise(self,*,expected_sha256,add=(),retract=()):
        with self._lock:
            a=self._head
            if (expected_sha256!=a.receipt or type(add) is not tuple or
                    type(retract) is not tuple or not (add or retract) or
                    len(add)>_MAX_ROWS or len(retract)>_MAX_ROWS):
                raise ValueError("stale or invalid revision")
            active={z.case_id:z for z in a.active}; used=set(a.used)
            for key,receipt in retract:
                if key not in active or receipt!=active[key].receipt:
                    raise ValueError("unbound original retraction")
                del active[key]
            for z,receipt in add:
                if type(z) is not SourceRows or z.case_id in used:
                    raise ValueError("source reused")
                # Validate bounded row before computing its supplied receipt.
                _rows(z)
                if z.receipt!=receipt:
                    raise ValueError("source receipt differs")
                active[z.case_id]=z; used.add(z.case_id)
            b=_validate(SourceArchive(a.scope,a.coordinates,a.vocab,a.width,a.ridge,a.version+1,
                                      tuple(active.values()),tuple(sorted(used)),a.receipt))
            result=_solve(b)
            self._head=b
            return result


def solve_archive(archive,*,expected_sha256,scope,coordinates):
    """Read immutable historical snapshot without replacing any live head."""
    a=_validate(archive)
    if a.receipt!=expected_sha256 or a.scope!=scope or a.coordinates!=coordinates:
        raise ValueError("wrong archive receipt/scope")
    return _solve(a)


@torch.no_grad()
def certify_winner(f,x,*,expected_sha256):
    """Conservative detached CPU dot-product rank bound only; no raw bypass."""
    c,v=_folded(f)
    if f.receipt!=expected_sha256:
        raise ValueError("wrong folded receipt")
    _tensor(x,torch.float32,(f.width,))
    if torch.get_float32_matmul_precision()!="highest" or not bool(torch.isfinite(x).all()):
        raise ValueError("unsupported numerical domain")
    absents=len(f.vocabulary)-len(f.support)
    cols=v.double()
    if absents:
        cols=torch.cat((cols,c.double()[:,None]),1)
    tiny=torch.finfo(torch.float32).tiny
    if bool((((cols.abs()>0)&(cols.abs()<tiny)).any()) or (((x.abs()>0)&(x.abs()<tiny)).any())):
        raise ValueError("subnormal input")
    if float(x.double().abs().max()*cols.abs().max())*f.width>torch.finfo(torch.float32).max/2:
        raise ValueError("overflow domain")
    k=2*f.width; u=2.**-24; u64=2.**-53
    gamma=k*u/(1-k*u); gamma64=k*u64/(1-k*u64)
    a=x.double(); exact=a@cols; sumabs=a.abs()@cols.abs()
    err=(gamma+gamma64*(1+gamma))*sumabs/(1-gamma64)+4*f.width*tiny
    win=int(exact.argmax()); high=exact+err
    high[win]=-torch.inf
    gap=float((exact-err)[win]-high.max()) if len(high)>1 else -math.inf
    idx=f.support[win] if win<len(f.support) else (
        next(i for i in range(len(f.vocabulary)) if i not in set(f.support)) if absents==1 else None)
    if idx is None or gap<=0:
        idx=None
    return dict(certified=idx is not None, winner_index=idx,
                winner_token=f.vocabulary[idx] if idx is not None else None,
                margin=gap,execution_permitted=False)
