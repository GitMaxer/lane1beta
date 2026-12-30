"""R16b conservative detached guard; no native, source/semantic, or output authority.
Fixed R15 coordinate and score schema (193 source features, eight scores).
Return convention matches donor: (scores_or_None, used_dense, reason).
"""
from dataclasses import dataclass
import math
import numpy as np

_N, _M = 193, 8
_EPS = np.finfo(np.float64).eps
_TINY = np.finfo(np.float64).tiny
_PIN = "afe69be4fc41654082a8bfb92e15bd2887ad2e22d0ce7813f99ae7aaea82603e"

def _gamma(n):
    return n*_EPS/(1.-n*_EPS)

def _f64(buf, shape=None):
    a = np.frombuffer(buf,dtype=np.float64)
    return a if shape is None else a.reshape(shape)

@dataclass(frozen=True, slots=True, init=False)
class StrictPrecompiledBank:
    """Immutable owned byte copies, bounded fixed shape, full feature check.

    Normal Python immutability, not protection against arbitrary process memory
    or untrusted code execution. No arbitrary callbacks; no implicit casting.
    """
    _matrix: bytes
    _rows: tuple
    _bound: bytes

    def __init__(self,matrix):
        if type(matrix) is not np.ndarray or matrix.dtype != np.dtype(np.float64) or matrix.shape != (_M,_N):
            raise ValueError("exact finite FP64 score matrix shape (8,193)")
        owned = np.array(matrix,copy=True,order="C")
        if not np.isfinite(owned).all():
            raise ValueError("nonfinite matrix")
        packed = tuple((indices.astype(np.int64).tobytes(),row[indices].tobytes())
                       for row in owned for indices in (np.flatnonzero(row),))
        k=max(len(indices)//8 for indices,_ in packed)
        try:
            # fsum avoids a loose/downward ordinary reduction estimate. Round
            # sum and bound outward; reject even potentially overflowing rows.
            sums=np.array([math.nextafter(math.fsum(map(abs,row)),math.inf) for row in owned])
            with np.errstate(over="ignore",invalid="ignore"):
                bound=np.nextafter((_gamma(_N)+_gamma(k)+2*_EPS)*sums+_TINY,math.inf)
        except (OverflowError,ValueError):
            raise ValueError("unbounded matrix row") from None
        if not np.isfinite(sums).all() or not np.isfinite(bound).all():
            raise ValueError("unbounded matrix row")
        object.__setattr__(self,"_matrix",owned.tobytes())
        object.__setattr__(self,"_rows",packed)
        object.__setattr__(self,"_bound",bound.tobytes())

    @property
    def matrix(self):
        return _f64(self._matrix,(_M,_N))

    @property
    def bound(self):
        return _f64(self._bound)

    def evaluate(self,x,threshold):
        # Observe full source once, copied before any numerical work; inactive
        # 0*NaN terms matter in the exact dense fallback.
        if type(x) is not np.ndarray or x.dtype != np.dtype(np.float64) or x.shape != (_N,):
            return None,False,"invalid_source_shape_or_dtype"
        if threshold is not None:
            if type(threshold) not in (float,int,np.float64):
                return None,False,"invalid_threshold"
            try:
                threshold=float(threshold)
            except (ValueError,OverflowError):
                return None,False,"invalid_threshold"
            if not math.isfinite(threshold) or threshold<0:
                return None,False,"invalid_threshold"
        source=np.array(x,copy=True,order="C")
        if not np.isfinite(source).all() or np.any(np.abs(source)>1.):
            return None,False,"out_of_range_source"
        scores=np.array([np.dot(_f64(w),source[np.frombuffer(i,dtype=np.int64)]) for i,w in self._rows])
        if not np.isfinite(scores).all():
            return None,False,"nonfinite_score"
        b=self.bound
        ab=np.abs(scores)
        # Compare with outward rounding around exact thresholds. The signed
        # zero, strict-margin and CAL boundary are all retained.
        def near_boundary(v,tol,target):
            lower=np.nextafter(v-tol,-np.inf)
            upper=np.nextafter(v+tol,np.inf)
            return bool(np.any((lower<=target)&(target<=upper)))
        near=near_boundary(ab,b,0.) or near_boundary(ab,b,1e-8)
        if threshold is not None:
            # Any score near threshold suffices (more conservative than using
            # only min(abs(score))). No target or authorization consulted.
            near=near or near_boundary(ab,b,threshold)
        ans=self.matrix@source if near else scores
        if not np.isfinite(ans).all():
            return None,False,"nonfinite_score"
        return ans,near,"dense_numeric_guard" if near else "sparse_precomputed_guard"
