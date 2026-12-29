"""Role-aware local projector update direction; no inference change."""
import torch
def project_eos(current,previous,alpha=1.,restore_current=False,cap=2.5):
    if current.shape!=previous.shape or not torch.isfinite(current).all() or not torch.isfinite(previous).all():raise ValueError('geometry')
    if not 0<=alpha<=1 or not 1<=cap<=4:raise ValueError('gain')
    x=current.double();p=previous.double();pp=float(p@p);overlap=float(x@p)
    if pp<=1e-12 or overlap<=0:return current.clone(),False
    v=x-alpha*(overlap/pp)*p
    if restore_current:
        cur=float(v@x)
        if cur>1e-12:v=v*min(cap,float(x@x)/cur)
    v=v.to(current)
    return v,True
