"""M341 exact opt-in weighted bipolar packed score, no dense key decoding.
Represent integer query as offset plus nonnegative difference bitplanes;
use full-atlas popcounts and exact integer accumulation. NumPy 1.26
fallback has identical math, but may be slower. Not a default hot path.
"""
import numpy as np
_COUNT=np.asarray([int(i).bit_count() for i in range(256)],dtype=np.uint8)

def packed_integer_dot(atlas,q,start=0,stop=None):
    if stop is None:stop=atlas.width
    raw=np.asarray(q)
    if not atlas.packed or type(start)is not int or type(stop)is not int or not 0<=start<stop<=atlas.width or raw.shape!=(stop-start,) or not np.issubdtype(raw.dtype,np.signedinteger):raise ValueError('packed exact signed integer query')
    q=raw.astype(np.int64)
    if max(-int(q.min()),int(q.max()))*len(q)>=2**24:raise ValueError('score outside exact fp32 integer budget')
    lo=start//8;hi=(stop+7)//8;pad_start=start-8*lo;span=(hi-lo)*8
    # q_min + common divisor * nonnegative integer bitplanes. Superposed
    # bipolar memories usually share parity, so common divisor removes a plane.
    base=int(q.min());delta=q-base;div=max(1,int(np.gcd.reduce(delta)));d=delta//div
    masks=[]
    def add(sel,weight):
        if not weight or not np.any(sel):return
        x=np.zeros(span,dtype=np.uint8);x[pad_start:pad_start+len(q)]=sel;packed=np.packbits(x,bitorder='little');masks.append((packed,int(weight),int(np.sum(sel))))
    add(np.ones(len(q),dtype=np.uint8),base)
    for bit in range(int(d.max()).bit_length()):add(((d>>bit)&1).astype(np.uint8),div*(1<<bit))
    out=np.zeros(len(atlas.ids),dtype=np.int32)
    count=getattr(np,'bitwise_count',None);wide=count is not None and (hi-lo)%8==0
    for i in range(0,len(out),8192):
        k=atlas._packed_keys[i:i+8192,lo:hi]
        if wide:k=k.view(np.uint64)
        acc=np.zeros(len(k),dtype=np.int32)
        for mask,weight,n in masks:
            if wide:mask=mask.view(np.uint64)
            z=np.bitwise_and(k,mask)
            pop=(count(z) if count is not None else _COUNT[z]).sum(axis=1,dtype=np.int32)
            acc+=(2*pop-n)*weight
        out[i:i+len(k)]=acc
    return out
