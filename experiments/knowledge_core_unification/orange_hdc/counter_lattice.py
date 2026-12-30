"""Exact necessary (not sufficient) invariant for integer bipolar trace."""
import numpy as np
from osc_recognition import require

def invalid(trace,count,parity=True):
 require(type(trace)is np.ndarray and trace.dtype==np.int16 and trace.ndim==1 and 0<len(trace)<=65536 and type(count)is int and 0<=count<=32767 and type(parity)is bool,'bounded exact active integer count');x=trace.astype(np.int32);v=abs(x)>count
 if parity:v|=((x-count)&1)!=0
 return v

def read_view(trace,count,parity=True):
 bad=invalid(trace,count,parity);q=trace.copy();q[bad]=0;return q,bad
