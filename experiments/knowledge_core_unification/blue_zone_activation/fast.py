"""Optimized candidate: lazy per-query transport, no dense projection matrix.
Only a query-lifetime scratch cache; no cached answer or memory read."""
import numpy as np
from .geometry import Geometry,Reader,Frame,ARMS,SLOTS,unit
class LazyReader(Reader):
    def read(self,frame,k=3,energy=1.,ado=0.,policy='adaptive'):
        if frame.mode!='factorized':return super().read(frame,k,energy,ado,policy)
        idx,g=self.route(frame,k,energy,ado,policy)
        res=np.zeros((8,3));cache={};parts=np.split(frame.h,[24,48])
        def lift(j):
            if j not in cache:
                x=parts[j];p,s=self.geo.lift[j];cache[j]=unit(np.resize(x,64)[p]*s)
            return cache[j]
        for i,w in zip(idx,g):
            i=int(i)
            if i<3:f=lift(i)
            elif i==3:
                a,b=lift(0),lift(1);f=a+b+8*a*b
            elif i==4:
                a,c=lift(0),lift(2);f=a+c+8*a*c
            elif i==5:
                b,c=lift(1),lift(2);f=b+c+8*b*c
            else:
                a,b,c=lift(0),lift(1),lift(2)
                f=a+b+c if i==6 else a+b+c+8*(a*b+b*c+c*a)
            x=unit(f[self.geo.width_index[i][:self.width//8]])
            res[i]=(x@self.weights[i])*w
        return res,idx,g

def fwht(x):
    v=np.asarray(x,float).copy()
    if v.shape!=(64,):raise ValueError('64D Walsh')
    s=1
    while s<64:
        w=v.reshape(-1,2*s);a=w[:,:s].copy();b=w[:,s:].copy();w[:,:s]=a+b;w[:,s:]=a-b;s*=2
    return v/8

class WalshGeometry(Geometry):
    def frame(self,roles,mode):
        if mode!='factorized':return super().frame(roles,mode)
        # Shared signed/permuted Walsh compression: same role key inventory
        # as external mode, zero dense projection parameters. The full Walsh
        # transform is exactly invertible; truncation to compact slots is not.
        a=np.array(roles,dtype=np.float64)
        if a.shape!=(3,64) or not np.isfinite(a).all():raise ValueError('three observed role fields')
        slices=[unit(fwht(unit(x)[p]*s)[:d])/np.sqrt(3) for x,p,s,d in zip(a,self.perm,self.sign,SLOTS)]
        return Frame(np.concatenate(slices),mode)
