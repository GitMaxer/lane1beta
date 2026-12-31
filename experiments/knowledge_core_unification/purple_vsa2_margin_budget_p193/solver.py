"""Small local gradient projection onto a fixed old-margin reserve."""
import torch
from ..purple_vsa2_margin_credit_p176.solver import Solver
class Budget(Solver):
    def project_budget(self,x,e,gain,slack):
        x=x.double();e=e.double();base=(self.X@x)*(self.D@e)*float(gain);b=base+slack.double();lam=torch.zeros_like(b)
        for _ in range(128):
            prev=lam.clone()
            for i in range(len(b)):lam[i]=max(0.,float(lam[i]-(b[i]+self.K[i]@lam)/self.K[i,i]))
            if float((lam-prev).abs().max())<1e-12:break
        rem=b+self.K@lam;g2=float(x.square().sum()*e.square().sum())*float(gain)**2;n2=g2+float(2*(lam@base)+lam@self.K@lam)
        feasible=float(rem.min())>=-1e-7 and n2>=-1e-8 and n2<=g2+max(1e-8,g2*1e-6)
        ratio=min(1.,max(0.,n2/max(g2,1e-30))**.5) if feasible else 0.
        return lam,ratio,feasible,float(rem.min()),float(b.min())
