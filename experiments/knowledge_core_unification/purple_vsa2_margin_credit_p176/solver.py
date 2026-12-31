"""Small dual projection for non-decreasing prior onset margins."""
import torch
class Solver:
    def __init__(self,x,targets,eos,n):
        self.X=x.detach().double().contiguous();self.targets=tuple(targets);self.eos=int(eos);self.D=torch.zeros((len(x),n),dtype=torch.float64,device=x.device)
        for i,t in enumerate(targets):self.D[i,int(t)]=1.;self.D[i,self.eos]=-1.
        self.K=(self.X@self.X.T)*(self.D@self.D.T);assert bool((self.K.diag()>0).all())
    def project(self,x,e,gain):
        x=x.double();e=e.double();b=(self.X@x)*(self.D@e)*float(gain);lam=torch.zeros_like(b)
        for _ in range(128):
            prev=lam.clone()
            for i in range(len(b)):
                lam[i]=max(0.,float(lam[i]-(b[i]+self.K[i]@lam)/self.K[i,i]))
            if float((lam-prev).abs().max())<1e-12:break
        rem=b+self.K@lam;g2=float(x.square().sum()*e.square().sum())*float(gain)**2
        n2=g2+float(2*(lam@b)+lam@self.K@lam)
        feasible=float(rem.min())>=-1e-7 and n2>=-1e-8 and n2<=g2+max(1e-8,g2*1e-6)
        ratio=min(1.,max(0.,n2/max(g2,1e-30))**.5) if feasible else 0.
        return lam,ratio,feasible,float(rem.min()),float(b.min())
    def margins(self,W):
        return torch.stack([x.to(W)@(W[:,t]-W[:,self.eos]) for x,t in zip(self.X,self.targets)])
