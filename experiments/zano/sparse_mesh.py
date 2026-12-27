import torch

class SparseMesh:
    """Fixed topology, weights grouped by integer delay. History[0] is t-1."""
    def __init__(self, n, pre, post, delay, weight):
        if n<1 or not (pre.ndim==post.ndim==delay.ndim==weight.ndim==1) or not (len(pre)==len(post)==len(delay)==len(weight)):
            raise ValueError('geometry')
        if any(v.dtype!=torch.int64 for v in (pre,post,delay)) or any(v.device!=weight.device for v in (pre,post,delay)):
            raise ValueError('index dtype/device')
        if not weight.is_floating_point() or not torch.isfinite(weight).all() or ((pre<0)|(pre>=n)|(post<0)|(post>=n)|(delay<1)|(delay>32)).any():
            raise ValueError('invalid edge')
        self.n=n
        self.groups=[]
        for d in sorted(set(delay.tolist())):
            m=delay==d
            matrix=torch.sparse_coo_tensor(torch.stack((post[m],pre[m])),weight[m],(n,n)).coalesce().to_sparse_csr()
            self.groups.append((d,matrix))
        self.depth=max((d for d,_ in self.groups),default=1)
    def deliver(self, history):
        if history.ndim!=3 or history.shape[0]<self.depth or history.shape[2]!=self.n:
            raise ValueError('history shape')
        out=torch.zeros_like(history[0])
        for d,w in self.groups:
            out=out+torch.sparse.mm(w,history[d-1].T).T
        return out
