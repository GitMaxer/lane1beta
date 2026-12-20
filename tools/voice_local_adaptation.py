"""Laboratory, per-zone running afferent reference. No outcome or token input."""
from __future__ import annotations


class LocalAfferentReference:
    def __init__(self):
        self._count = 0
        self._mean = None

    def _check(self,x):
        import torch
        if (not isinstance(x,torch.Tensor) or x.ndim!=3 or x.shape[1]!=1 or not x.numel()
                or not x.is_floating_point() or not x.isfinite().all()
                or (self._mean is not None and (x.shape!=self._mean.shape
                    or x.device!=self._mean.device or x.dtype!=self._mean.dtype))):
            raise ValueError("Expected finite aligned [zones,1,width] afferents")

    def observe(self,x):
        self._check(x)
        # One observation per presented onset. Never called by transform.
        sample=x.detach()
        mean=(sample.clone() if self._mean is None else
              self._mean.lerp(sample,1.0/(self._count+1)))
        self._check(mean)
        self._mean=mean
        self._count+=1

    def transform(self,x):
        self._check(x)
        if self._mean is None:
            return x.detach().clone()
        return self._local(x,self._mean)

    def zone(self,index,x):
        if self._mean is None or not 0<=index<len(self._mean) or x.shape!=self._mean[index].shape:
            raise ValueError("Missing or incompatible zone")
        return self._local(x,self._mean[index])

    @staticmethod
    def _local(x,mean):
        import torch
        x=x.detach()
        delta=x-mean
        length=delta.norm(dim=-1,keepdim=True)
        unit=delta/torch.where(length>0,length,1)
        value=torch.where(length>0,unit*x.norm(dim=-1,keepdim=True),x)
        if not value.isfinite().all():
            raise ValueError("Nonfinite local contrast")
        return value

    def state_dict(self):
        return dict(count=self._count,mean=None if self._mean is None else self._mean.clone())

    @classmethod
    def restore(cls,state):
        if not isinstance(state,dict) or set(state)!={"count","mean"}:
            raise ValueError("Invalid reference")
        n=state["count"]
        if type(n) is not int or n<0 or (n==0)!=(state["mean"] is None):
            raise ValueError("Inconsistent observation count")
        ref=cls()
        if n:
            ref.observe(state["mean"])
            ref._count=n
        return ref
