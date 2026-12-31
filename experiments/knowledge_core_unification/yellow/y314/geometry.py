"""Target-free anchor translation; no native dependency or source authority."""
import numpy as np

def anchors(rows,names):
    if not names or len(set(names)) != len(names):
        raise ValueError('unique nonempty anchor group required')
    d=[]
    for s in names:
        z=np.asarray(rows[s,0],dtype=np.float64)
        if z.shape!=(2,128) or not np.isfinite(z).all():
            raise ValueError('invalid anchor pair')
        d.append(z[1]-z[0])
    return np.mean(d,axis=0)
