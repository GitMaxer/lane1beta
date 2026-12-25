"""Opt-in observational MR diagnostic; never controls native dynamics."""
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class ReverberationResult:
    ready: bool
    reason: str
    samples: int
    dt_ms: float
    estimate: float | None = None
    amplitude: float | None = None
    tau_ms: float | None = None
    fit_r2: float | None = None
    signed_lag_slopes: tuple = ()
    provenance: str = 'observational_uniform_tick_MR_not_causal'

def estimate_reverberation(activity, ticks, exposed=None, *, dt_ms=1.0, min_samples=256, max_lag=12, min_informative_lags=3, min_r2=0.65):
    """Strict signed MR on one consecutive fully exposed uniform-tick window.

    No interpolation, absolute covariance, heuristic tone, synthetic silence,
    or clipping to a target. Stationary reverberation fit cannot establish
    causal branching or supercriticality. Not a replacement controller.
    """
    if not math.isfinite(dt_ms) or dt_ms <= 0 or type(min_samples) is not int or min_samples < 32 or type(max_lag) is not int or not 3 <= max_lag < min_samples//4 or type(min_informative_lags) is not int or not 2 <= min_informative_lags <= max_lag or not math.isfinite(min_r2) or not 0 <= min_r2 <= 1:
        raise ValueError('invalid MR configuration')
    a=np.asarray(activity,dtype=np.float64); t=np.asarray(ticks)
    if a.ndim!=1 or t.ndim!=1 or len(a)!=len(t) or t.dtype.kind not in 'iu' or not np.isfinite(a).all() or np.any(a<0):
        raise ValueError('activity must be finite nonnegative 1D and ticks integral 1D')
    n=len(a)
    def no(reason, slopes=(), score=None):
        return ReverberationResult(False,reason,n,float(dt_ms),fit_r2=score,signed_lag_slopes=tuple(map(float,slopes)))
    if exposed is not None:
        e=np.asarray(exposed)
        if e.ndim!=1 or len(e)!=n or e.dtype.kind!='b':raise ValueError('exposure must be matching boolean vector')
        if not e.all():return no('incomplete_exposure')
    if n>1 and not np.all(np.diff(t)==1):return no('nonuniform_or_missing_tick')
    if n<min_samples:return no('insufficient_samples')
    sd=float(a.std())
    if not math.isfinite(sd):return no('nonfinite_variance')
    if sd <= max(1e-10,abs(float(a.mean()))*1e-9):return no('silent_or_constant')
    x=(a-a.mean())/sd
    # Lightweight fail-closed stationarity screen; not a formal stationarity test.
    q=np.array_split(x,4); idx=np.arange(n,dtype=float);idx-=idx.mean()
    trend=float(abs(np.dot(x,idx)/(np.linalg.norm(x)*np.linalg.norm(idx))))
    variances=[float(v.var()) for v in q]
    if trend>.25 or max(float(v.mean()) for v in q)-min(float(v.mean()) for v in q)>.75 or min(variances)<.1*max(variances):return no('nonstationary_window')
    ks=np.arange(1,max_lag+1,dtype=float)
    slopes=[]
    for k in range(1,max_lag+1):
        u=x[:-k];v=x[k:];u=u-u.mean();v=v-v.mean()
        den=float(np.dot(u,u))
        if den<=1e-12:return no('degenerate_lag',slopes)
        slopes.append(float(np.dot(u,v)/den))
    rs=np.array(slopes); floor=1.0/math.sqrt(n)
    if not np.all(rs[:min_informative_lags]>floor):return no('insufficient_positive_lags',rs)
    ms=np.linspace(.001,.999,999); basis=ms[:,None]**ks
    amp=np.sum(basis*rs,axis=1)/np.sum(basis*basis,axis=1)
    sse=np.sum((basis*amp[:,None]-rs)**2,axis=1)
    sse[amp<=0]=np.inf; j=int(np.argmin(sse)); m=float(ms[j]);A=float(amp[j])
    if not math.isfinite(float(sse[j])) or m>=.998:return no('indeterminate_boundary',rs)
    total=float(np.sum((rs-rs.mean())**2))
    if total<=1e-12:return no('degenerate_fit',rs)
    r2=1-float(sse[j])/total
    if r2<min_r2:return no('poor_signed_lag_fit',rs,r2)
    return ReverberationResult(True,'stationary_reverberation_fit',n,float(dt_ms),m,A,-float(dt_ms)/math.log(m),r2,tuple(map(float,rs)))
