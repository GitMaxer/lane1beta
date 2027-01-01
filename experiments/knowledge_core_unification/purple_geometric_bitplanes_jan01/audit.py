"""Independent low-plane derivation from exact *numeric* inverse coordinates.
Audit only: encoder never sees x or source fields, no retained x.
"""
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout,Q

def mask_values(w,mask):return np.array([(i&mask).bit_count()&1 for i in range(w)],dtype=np.uint8)
def derive(l,x):
    require(type(l)is Layout and type(x)is np.ndarray and x.dtype==np.int64 and x.shape==(l.r,)and np.all(x>=-Q)and np.all(x<=Q),'exact independent coordinate audit')
    w=l.width;low=np.zeros(w,dtype=np.uint8);high=np.zeros(w,dtype=np.uint8);sign=np.unpackbits(np.frombuffer(l.sign_bits,np.uint8),bitorder='big').reshape(len(l.keys),w);j=0
    for s,raw in enumerate(l.columns):
        sg=np.zeros(w,dtype=np.uint8);cols=np.frombuffer(raw,'<u2').reshape(-1,3)
        for a,b,c in cols:
            for v in (int(a),int(b)):
                d=mask_values(w,v^int(c));u=mask_values(w,v);z=int(x[j]);j+=1
                if (z>>1)&1:high^=d
                if z&1:
                    # Add low bit d to previous modulo4 sum: carry L*d.
                    high^=low&d;high^=d&u;low^=d;sg^=d
        high^=sg&sign[s]
    require(j==l.r,'exact coordinate count');return 2*low.astype(np.int64)+4*high.astype(np.int64)
