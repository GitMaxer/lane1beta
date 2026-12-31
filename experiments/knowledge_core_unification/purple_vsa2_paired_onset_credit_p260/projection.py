"""Protect an observed same-episode onset margin from its own EOS update."""
import math,torch
def plan(onset,x,error,gain,target,eos):
    if target==eos:raise ValueError('onset target is EOS')
    h=onset.detach().double();v=x.detach().double();e=error.detach().double()
    g=float(gain);base=float(h@v)*float(e[target]-e[eos])*g
    g2=float(v.square().sum()*e.square().sum())*g*g;den=2*float(h.square().sum())
    if den<=1e-20 or g2==0:return dict(base=base,coef=0.,ratio=1.,norm=math.sqrt(max(g2,0.)))
    lam=max(0.,-base/den);n2=max(0.,g2+2*lam*base+lam*lam*den)
    return dict(base=base,coef=lam,ratio=min(1.,math.sqrt(n2/g2)),norm=math.sqrt(n2))
