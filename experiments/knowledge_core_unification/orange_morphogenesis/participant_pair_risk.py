"""Finite-sample marginal group risk for a fixed scalar mismatch score.

For independent/exchangeable participant groups, compute the minimum
score of all declared mismatches inside each participant. Lower score
means more plausible pair. With n calibration groups, threshold strictly
below the k-th smallest group score, k=floor(alpha*(n+1)). By exchangeable
ranks, P(any declared false accept in a new group) <= k/(n+1).
This is marginal (calibration+future), not a conditional high-confidence
risk guarantee, and does not cover cross-group or arbitrary adversarial
pairs. Scores and mismatch construction must be fixed before CAL.
"""
import math
import numpy as np

def threshold(group_minima,alpha):
    v=np.asarray(group_minima,float)
    if v.ndim!=1 or not len(v) or np.any(np.isnan(v)) or not math.isfinite(alpha) or not 0<alpha<1:raise ValueError('finite rank calibration')
    n=len(v);k=int(math.floor(alpha*(n+1)))
    if k==0:return -math.inf,0.,0
    q=float(np.partition(v,k-1)[k-1])
    return float(np.nextafter(q,-np.inf)),k/(n+1),k
