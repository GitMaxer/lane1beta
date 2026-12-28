"""Research-only bounded orthogonal memory slots over actual observed keys."""
from __future__ import annotations
import torch

class OrthogonalCueIndex:
    def __init__(self,x,rank,mode="online",half=True):
        if x.ndim!=2 or len(x)<2 or x.dtype!=torch.float32 or not torch.isfinite(x).all() or not 1<=rank<=min(x.shape) or mode not in ("online","svd"):raise ValueError("invalid observed slot index")
        self.width=x.shape[1];self.count=len(x);self.mode=mode;d=x.double()
        if mode=="svd":_,_,vh=torch.linalg.svd(d,full_matrices=False);b=vh[:rank]
        else:
            rows=[]
            for row in d:
                r=row.clone()
                for _ in range(2):
                    if rows:
                        a=torch.stack(rows);r-=a.T@(a@r)
                if float(r.norm())>1e-8:rows.append(r/r.norm())
                if len(rows)==rank:break
            if not rows:raise ValueError("empty slot basis")
            b=torch.stack(rows)
        dtype=torch.float16 if half else torch.float32
        self.basis=b.to(dtype);self.coeff=(d@b.T).to(dtype)
        approx=self.coeff.double()@self.basis.double();self.radius=(d-approx).norm(dim=1)
    def report(self):
        return dict(rank=len(self.basis),mode=self.mode,original_bytes=self.count*self.width*4,resident_tensor_bytes=sum(t.numel()*t.element_size() for t in (self.basis,self.coeff,self.radius)),mean_radius=float(self.radius.mean()))
    def select(self,q,floor=.9,gap=.1):
        if q.shape!=(self.width,) or q.dtype!=torch.float32 or not torch.isfinite(q).all() or not 0<=floor<=1 or not 0<=gap<=2:raise ValueError("invalid bounded query")
        b=self.basis.double();c=self.coeff.double();approx=c@(b@q.double());n=float(q.double().norm());row_norm=(c@b).norm(dim=1)
        err=self.radius*n+2e-6+self.width*2**-23*n*(row_norm+self.radius)
        lo=approx-err;hi=approx+err;i=int(approx.argmax());other=hi.clone();other[i]=-torch.inf
        yes=bool(lo[i]>=floor and lo[i]-other.max()>=gap);no=bool(hi.max()<floor)
        return dict(identity=i if yes else None,status="accept" if yes else "reject" if no else "uncertain",approx_top=i,error_max=float(err.max()))
