"""Conservative incremental all-seen span; retain source rows for SVD fallback."""
from hashlib import sha256
import numpy as np
from ..y332.geometry import old_span

class Span:
    def __init__(self,width):
        if type(width) is not int or width<1:raise ValueError('width')
        self.width=width;self.rows=[];self.keys=set();self._q=np.empty((width,0),dtype=np.float64);self._rinv=np.empty((0,0),dtype=np.float64);self.fallback=False;self.duplicates=0;self.appends=0;self.rebuilds=0
    @property
    def basis(self):
        return self._q
    def _rebuild(self):
        self._q=old_span(self.rows,self.width);self.rebuilds+=1;self.fallback=True
    def add(self,x):
        a=np.ascontiguousarray(x,dtype=np.float64)
        if a.shape!=(self.width,) or not np.isfinite(a).all() or abs(float(np.linalg.norm(a))-1)>1e-10:raise ValueError('normalized feature')
        a=a.copy();self.rows.append(a);key=sha256(a.tobytes()).digest()
        if self.fallback:
            self._rebuild();return
        if key in self.keys:
            # Hash is only a prefilter: exact array comparison confirms identity.
            if any(np.array_equal(a,b) for b in self.rows[:-1]):
                self.duplicates+=1;return
            self._rebuild();return
        self.keys.add(key);Q=self._q;r=Q.shape[1]
        if r==self.width:return
        c=Q.T@a;u=a-Q@c;h=Q.T@u;u=u-Q@h;c=c+h;n=float(np.linalg.norm(u))
        if n<=1e-8:
            self._rebuild();return
        q=u/n;inv=np.zeros((r+1,r+1),dtype=np.float64);inv[:r,:r]=self._rinv;inv[:r,r]=-(self._rinv@c)/n;inv[r,r]=1/n
        bound=1/float(np.linalg.norm(inv,'fro'))
        # Old Q already certified. Check only new cross coordinates and norm,
        # avoiding an O(width*r^2) full Gram rebuild per append.
        if bound<=1e-8 or (r and np.max(abs(Q.T@q))>1e-12) or abs(float(q@q)-1)>1e-12:
            self._rebuild();return
        self._q=np.column_stack((Q,q));self._rinv=inv;self.appends+=1
