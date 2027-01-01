"""Necessary native spike condition accounting analytic idle rehydration.
Only exact contiguous current cortical clock and known last-active tick,
dt=1ms, native subtract/clamp of refractory. If nobody eligible after
rehydration, no own spike can be produced; otherwise unknown.
"""
from hashlib import sha256
import json
import numpy as np

def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def predict(refr,*,clock,next_tick,last_active,dt,zone):
 a=np.asarray(refr)
 if a.dtype!=np.float32 or a.size!=128 or not np.isfinite(a).all() or np.any(a<0):raise ValueError('finite native FP32 refractory')
 if any(type(x) is not int for x in (clock,next_tick,last_active,zone)) or zone not in (0,1,2) or not 0<=last_active<=clock or next_tick!=clock+1 or type(dt) not in (int,float) or dt!=1.:raise ValueError('contiguous native clock and exact idle contract')
 gap=next_tick-last_active-1
 if gap>=2**24:raise ValueError('outside exact representable idle interval')
 after=np.maximum(a-np.float32(gap),np.float32(0.))
 data=dict(scope='native_three_zone_pre_rehydration_refractory_v1',zone=zone,clock=clock,next_tick=next_tick,last_active=last_active,dt=float(dt),idle_ticks=gap,before_sha=sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),after_sha=sha256(np.ascontiguousarray(after).tobytes()).hexdigest(),eligible=int(np.sum(after<=0)),status='impossible_own_spike' if np.all(after>0) else 'unknown')
 return after,dict(data,sha=digest(data))
