"""Bounded training-only orthogonal eligibility, no decoder-time state."""
class Residual:
    def __init__(self,mode):
        if mode not in ('opposite','pooled','stock'):raise ValueError('mode')
        self.mode=mode;self.sums={};self.counts={};self.records=[]
    def credit(self,x,phase):
        import torch
        assert phase in ('eos','content')
        other='content' if phase=='eos' else 'eos'
        keys=(other,) if self.mode=='opposite' else ('eos','content')
        count=sum(self.counts.get(k,0) for k in keys);norm=float(x.norm());gain=1.;out=x;used=False
        if self.mode!='stock' and count>=2 and norm>0:
            mean=sum((self.sums[k] for k in keys if k in self.sums))/count
            denom=mean.square().sum()
            if float(denom)>0:
                z=x-mean*(torch.dot(x,mean)/denom);zn=float(z.norm());gain=zn/norm
                if gain>=.1:
                    out=z*(norm/zn);used=True
                    assert abs(float(out.norm())-norm)<=max(1e-6,norm*1e-5)
        self.sums[phase]=self.sums.get(phase,torch.zeros_like(x))+x.detach();self.counts[phase]=self.counts.get(phase,0)+1
        self.records.append(dict(phase=phase,previous=count,ratio=gain,applied=used,cos=float(torch.dot(x,out)/(x.norm()*out.norm())) if norm and float(out.norm()) else None))
        return out
