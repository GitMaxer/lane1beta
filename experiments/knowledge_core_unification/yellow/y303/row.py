"""Compact row-level checked projector; exact dense path for low coverage."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..y281.moments import frozen
from ..y302.read import Projector,upper_norm,gamma

@dataclass(frozen=True,slots=True)
class Rows:
    x:np.ndarray
    c:np.ndarray
    bound:np.ndarray
    direct_round_bound:float
    root:str

class RowProjector(Projector):
    def prepare(self,x):
        x=np.asarray(x,float);d,k=self.U.shape
        if x.ndim!=2 or x.shape[1]!=d or not len(x) or not np.isfinite(x).all() or np.max(abs(x))>1e6 or np.max(abs(self.W))>1e6:raise ValueError('observed bounded states')
        c=x@self.U;r=x-c@self.U.T;rn=upper_norm(r,1,True);rU=r@self.U
        r_err=upper_norm(gamma(k+2)*(abs(x)+abs(c)@abs(self.U.T)),1,True)
        ru=upper_norm(rU,1,True)+upper_norm(gamma(d+2)*abs(r)@abs(self.U),1,True)
        xn=upper_norm(x,1,True);cn=upper_norm(c,1,True);out=np.zeros(len(x))
        # Same per-column checked envelope, but only the row maximum survives.
        for start in range(0,self.W.shape[1],64):
            s=slice(start,start+64);primary=rn*(self.n_norm[s]+self.n_err[s])+ru*self.t_norm[s]+r_err*self.w_norm[s]
            simple=(rn+r_err)*self.w_norm[s]
            rounding=gamma(d+2)*xn*self.w_norm[s]+gamma(k+2)*cn*self.t_norm[s]
            b=np.nextafter((np.minimum(primary,simple)+rounding)*(1+gamma(d+k+16)),np.inf)
            out=np.maximum(out,np.max(b,axis=1))
        if not np.isfinite(out).all():raise ValueError('error envelope')
        p=Rows(frozen(x),frozen(c),frozen(out),float(2*gamma(d+2)*np.max(xn)*np.max(self.w_norm)),self._root)
        self._issued[id(p)]=p
        if len(self._issued)>64:self._issued.pop(next(iter(self._issued)))
        return p
    def read(self,p,atol):
        if type(p) is not Rows or self._issued.get(id(p)) is not p or p.root!=self._root:raise ValueError('unissued observation')
        if not np.isfinite(atol) or atol<0:raise ValueError('requested tolerance')
        good=p.bound<=atol
        # The threshold is a fixed conservative operation-cost policy, not fitted to held data.
        if atol==0 or p.direct_round_bound>atol or good.sum()*8<len(good):return p.x@self.W,np.zeros_like(good)
        if good.all():return p.c@self.T,good
        out=np.empty((len(good),self.W.shape[1]),dtype='<f8')
        out[good]=p.c[good]@self.T;out[~good]=p.x[~good]@self.W
        return out,good
