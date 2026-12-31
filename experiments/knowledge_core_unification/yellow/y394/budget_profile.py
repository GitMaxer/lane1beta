"""Source-disjoint calibration of a literal-query-independent event budget."""
import numpy as np
def profile(schedules):
    x=np.asarray(schedules)
    if x.ndim!=3 or x.shape[1:]!=(8,2) or not len(x) or x.dtype.kind not in 'iu' or np.any(x<0) or np.any(x>128):raise ValueError('actual finite spike schedules')
    # Fixed rounded lower median: minimizes L1 discrepancy without using
    # held outcomes. Envelope is observed range, not a population guarantee.
    y=np.sort(x,axis=0);m=y[(len(x)-1)//2]
    return dict(median=m,minimum=y[0],maximum=y[-1])
def compare(pred,truth,lo,hi):
    a=np.asarray(pred);b=np.asarray(truth);l=np.asarray(lo);h=np.asarray(hi)
    if any(v.shape!=(8,2) or v.dtype.kind not in 'iu' or np.any(v<0) or np.any(v>128) for v in (a,b,l,h)) or np.any(l>h):raise ValueError('bounded schedule')
    diff=a.astype(int)-b.astype(int)
    return dict(exact=int(np.count_nonzero(diff==0)),coordinates=16,total_reference=int(b.sum()),total_predicted=int(a.sum()),absolute_error=int(abs(diff).sum()),signed_error=int(diff.sum()),envelope_covered=int(np.count_nonzero((b>=l)&(b<=h))),envelope_width=int((h-l).sum()),full_exact=bool(np.all(diff==0)))
