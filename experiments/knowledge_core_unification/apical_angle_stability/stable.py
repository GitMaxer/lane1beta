"""Research-only verifier for G14 angle; original output arithmetic unchanged.

Small angles are ill-conditioned for acos(dot) when the FP32 dot rounds to 1.
Measure the angle of the *represented* vectors in FP64 with atan2 of the
orthogonal residual. No owner, hooks, score policy, targets or permission.
"""
from __future__ import annotations
import math
import torch

def represented_angle(x:torch.Tensor,y:torch.Tensor)->float:
    if x.shape!=y.shape or x.ndim!=1 or x.dtype!=torch.float32 or y.dtype!=torch.float32 or not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
        raise ValueError('finite, same-shape FP32 representations required')
    a=x.detach().double();b=y.detach().double();na=float(a.norm());nb=float(b.norm())
    if not na>0 or not nb>0: raise ValueError('nonzero represented directions required')
    a=a/na;b=b/nb;dot=torch.dot(a,b).clamp(-1.,1.);res=(b-dot*a).norm();return math.atan2(float(res),float(dot))

def verify_residual(source,output,alpha,*,tol=2e-6):
    if type(alpha) not in (float,int) or not math.isfinite(alpha) or not 0<alpha<=.35 or type(tol) not in (float,int) or tol!=2e-6:
        raise ValueError('fixed bounded alpha and donor tolerance')
    a=represented_angle(source,output)
    if abs(float(output.norm())-1)>=tol or abs(a-alpha)>=tol:raise ValueError('represented source residual norm/angle mismatch')
    return a

def residual_component(source,normal,alpha):
    """The exact donor FP32 residual formula, with robust verification only.

    This is not a replacement for donor mode/score/owner qualification.
    Caller supplies already qualified source and angle; degenerate tangent
    returns explicit zero as the donor does and never permits execution.
    """
    if source.shape!=(64,) or normal.shape!=(64,) or source.dtype!=torch.float32 or normal.dtype!=torch.float32 or not bool(torch.isfinite(source).all()) or not bool(torch.isfinite(normal).all()) or float(source.norm())<=0:
        raise ValueError('finite nonzero source and exact 64D FP32 normal required')
    if type(alpha) not in (float,int) or not math.isfinite(alpha) or not 0<alpha<=.35:raise ValueError('bounded angle required')
    q=torch.nn.functional.normalize(source,dim=0);z=normal-torch.dot(normal,q)*q
    if float(z.norm())<1e-8:return torch.zeros_like(normal),None
    y=math.cos(alpha)*q+math.sin(alpha)*torch.nn.functional.normalize(z,dim=0)
    return y,verify_residual(q,y,alpha)
