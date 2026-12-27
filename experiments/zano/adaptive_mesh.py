"""Small recurrent reference, delivery-time weights, external error signal."""
import math

class Mesh:
    def __init__(self,n,edges,lr=.01):
        self.n=n; self.edges=tuple(edges); self.lr=lr
        if type(n) is not int or n<1 or not 0<=lr<=1: raise ValueError("configuration")
        for p,q,d,w in self.edges:
            if not (0<=p<n and 0<=q<n and type(d) is int and 1<=d<=32 and -1<=w<=1): raise ValueError("edge")
        self.w=[e[3] for e in self.edges]
        self.trace=[0.]*len(self.edges)
        self.x=[0.]*n; self.energy=[1.]*n
        self.history=[[0.]*n for _ in range(max((e[2] for e in self.edges),default=1))]
    def tick(self,drive,error=None,da=1.):
        if len(drive)!=self.n or any(not math.isfinite(v) for v in drive) or not 0<=da<=1: raise ValueError("input")
        if error is not None and (len(error)!=self.n or any(not math.isfinite(v) or abs(v)>1 for v in error)): raise ValueError("error")
        incoming=list(drive); debit=[0.]*self.n
        a=-math.expm1(-1/20)
        for i,(p,q,d,_) in enumerate(self.edges):
            pre=self.history[d-1][p]
            incoming[q]+=self.w[i]*pre
            self.trace[i]+=a*(pre-self.trace[i])
            if error is not None:
                w=max(-1.,min(1.,self.w[i]+self.lr*da*self.energy[q]*self.trace[i]*error[q]))
                debit[q]+=.1*abs(w-self.w[i]); self.w[i]=w
        old=self.x
        self.x=[x+a*(e*max(0.,math.tanh(u))-x) for x,e,u in zip(old,self.energy,incoming)]
        self.energy=[max(0.,min(1.,e+.01*(1-e)-.02*x*e-c)) for e,x,c in zip(self.energy,old,debit)]
        self.history.insert(0,self.x[:]); self.history.pop()
        return tuple(self.x)
