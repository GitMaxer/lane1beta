"""Static delayed transport projection with independent edge identities."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Contacts:
    ids: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    delay: torch.Tensor
    weight: torch.Tensor

class SparseMesh:
    """Fixed topology; CSR is a derived delivery view, not contact storage.

    Input order is the stable edge identity. Two contacts may have the same
    coordinates and delay; their independent weights are retained. The
    projection sums such contacts for *linear* delivery only. The weights
    of this projection apply at delivery time, not emission time.
    """
    def __init__(self,n,pre,post,delay,weight):
        if type(n) is not int or n<1 or not (pre.ndim==post.ndim==delay.ndim==weight.ndim==1) or not (len(pre)==len(post)==len(delay)==len(weight)):
            raise ValueError('geometry')
        if any(v.dtype!=torch.int64 for v in (pre,post,delay)) or any(v.device!=weight.device for v in (pre,post,delay)):
            raise ValueError('index dtype/device')
        if weight.dtype not in (torch.float32,torch.float64) or not bool(torch.isfinite(weight).all()) or bool(((pre<0)|(pre>=n)|(post<0)|(post>=n)|(delay<1)|(delay>32)).any()):
            raise ValueError('invalid edge')
        self.n=n
        self.dtype=weight.dtype
        self.device=weight.device
        self._pre,self._post,self._delay,self._weight=(v.detach().clone() for v in (pre,post,delay,weight))
        groups=[]
        for d in sorted(set(self._delay.tolist())):
            m=self._delay==d
            matrix=torch.sparse_coo_tensor(torch.stack((self._post[m],self._pre[m])),self._weight[m],(n,n)).coalesce().to_sparse_csr()
            if not bool(torch.isfinite(matrix.values()).all()):
                raise ValueError("projection overflow")
            groups.append((d,matrix))
        self._groups=tuple(groups)
        self.depth=max((d for d,_ in groups),default=1)

    @property
    def groups(self):
        return tuple((d,w.clone()) for d,w in self._groups)

    def contacts(self):
        return Contacts(torch.arange(len(self._weight),device=self.device),
                        self._pre.clone(),self._post.clone(),self._delay.clone(),self._weight.clone())

    def with_weights(self,weights):
        """Return a new projection with the same stable contact IDs."""
        if weights.shape!=self._weight.shape or weights.dtype!=self.dtype or weights.device!=self.device:
            raise ValueError("weight geometry")
        return SparseMesh(self.n,self._pre,self._post,self._delay,weights)

    def deliver(self,history):
        if history.ndim!=3 or history.shape[0]<self.depth or history.shape[2]!=self.n or history.dtype!=self.dtype or history.device!=self.device:
            raise ValueError('history shape/dtype/device')
        if not bool(torch.isfinite(history[:self.depth]).all()):
            raise ValueError("nonfinite history")
        out=torch.zeros_like(history[0])
        for d,w in self._groups:
            out=out+torch.sparse.mm(w,history[d-1].T).T
        if not bool(torch.isfinite(out).all()):
            raise ValueError("delivery overflow")
        return out
