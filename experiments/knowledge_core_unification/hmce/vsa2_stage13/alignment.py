"""Bounded differential transfer and independently calibrated semantic objective."""
import numpy as np
import torch
from ..vsa2_stage12.geometry import unit
from ...hkb.lattice import Field
from ...global_merge.native_memory_response import code,interact

def margins(model,x,y):
    # Signed one-vs-rest margin; undefined for absent semantic factors.
    center,scale,a,cs=model
    q=a@((x-center)/scale);out=[]
    for j,c in zip(y,cs):
        z=q@c
        out.append(float(z[j]-np.max(np.delete(z,j))) if j>=0 else 0.)
    return np.array(out)

def select(scores):
    """Choose one supported policy on development data, not held outcome.
    Require fixed-cal correct increase, no additional wrong or unknown,
    positive signed semantic gain and nontrivial actual downstream movement.
    """
    base=scores['stock'];valid=[]
    for name,r in scores.items():
        if name=='stock':continue
        if (r['correct']>base['correct'] and r['wrong']<=base['wrong']
            and r['unknown_admit']<=base['unknown_admit']
            and r['margin_delta']>1e-8 and r['effect']>1e-8
            and r['positive_groups']>=2):
            valid.append((r['correct'],-r['wrong'],-r['unknown_admit'],r['margin_delta'],-r['effect'],name))
    return max(valid)[-1] if valid else 'stock'

def qualify_changes(changes,target):
    """Independently supported directed benefit, penalize other-factor harm."""
    a=np.asarray(changes,float)
    if a.ndim!=2 or a.shape[1]!=4 or len(a)<2:raise ValueError('independent source groups required')
    d=a[:,target];others=np.delete(a,target,axis=1)
    cost=np.maximum(-others,0.).mean()
    score=float(d.mean()-.5*cost)
    return (score if sum(d>1e-7)>=2 and score>1e-7 else 0.,int(sum(d>1e-7)),float(cost))

def mean_proposal(p0,proposals):
    if not proposals:raise ValueError('native proposals required')
    return tuple((a+torch.stack([p[z][0]-a for p in proposals]).mean(0),
                  w+torch.stack([p[z][1]-w for p in proposals]).mean(0))
                 for z,(a,w) in enumerate(p0))

def direction(p0,proposal,k,dose=.12):
    """Use actual native alpha proposal's sign/relative support in one branch.
    Redistribute gain, not mass; each row sums to its original total.
    Amplification is explicitly experimental, not a native learner update.
    """
    if not 0<=k<7 or not 0<dose<=.2:raise ValueError('bounded branch dose')
    out=[]
    for (a,w),(b,_) in zip(p0,proposal,strict=True):
        assert a.shape[-1]==7 and torch.isfinite(a).all() and (a>0).all()
        raw=(b-a)[:,k];den=raw.abs().max().clamp_min(1e-12)
        signal=(raw/den)*a.mean(-1)*dose
        d=-signal[:,None].expand_as(a).clone()/6;d[:,k]=signal
        out.append(d)
    return tuple(out)

def install_direction(p0,dirs,*,shift=0,cap=.15):
    """Same row mass and support; rotate the exact contrast for dose control.
    Bound both real and rotated direction with one common rowwise scale.
    """
    if type(shift) is not int or not 0<=shift<7 or not 0<cap<=.2:raise ValueError('bounded control')
    if not dirs:return tuple((a.clone(),w.clone()) for a,w in p0)
    out=[]
    for z,(a,w) in enumerate(p0):
        d=torch.stack([x[z] for x in dirs]).mean(0)
        d=d-d.mean(-1,keepdim=True);n=d.abs().amax(-1,keepdim=True)
        s=torch.minimum(torch.ones_like(n),cap*a.amin(-1,keepdim=True)/n.clamp_min(1e-12));d=d*s
        e=d.roll(shift,dims=-1);b=a+e
        # Sum the *stored* float32 values in float64. A float32 reduction
        # adds its own summation-roundoff and may falsely reject fixed mass.
        # This changes the diagnostic only; installed a+e is unchanged.
        residual=float((b.double().sum(-1)-a.double().sum(-1)).abs().max())
        low_precision=float((b.sum(-1)-a.sum(-1)).abs().max())
        assert residual<=1e-6 and (b>0).all(), (residual,low_precision)
        if low_precision>1e-6:
            print('row mass reduction roundoff: fp32',low_precision,'fp64',residual,flush=True)
        assert torch.max((b-a).abs() / a)<=cap+1e-6
        out.append((b,w.clone()))
    return tuple(out)

class FactorCharts:
    """One typed tangent per factor, canonical row addresses remain fixed.
    The active signed tangents are projected jointly and normalized. Multiple
    angles do not imply additional independent dimensions or capacity.
    """
    def __init__(self,charts,axes):
        self.charts=charts;self.axes=axes
    def transport(self,f,angles):
        if len(angles)!=len(self.axes) or any(not np.isfinite(a) or abs(a)>.25 for a in angles):raise ValueError('bounded angles')
        z=code(f);ds=[]
        for i,l,w in f.rows:
            if i not in self.charts.centers:continue
            k=next((k for k,a in enumerate(self.axes) if i in a),None)
            if k is None or not angles[k]:continue
            u=code(Field(((i,l,w),)));p=self.charts.centers[i]
            v=p-float(p@u)*u
            if np.linalg.norm(v)>1e-10:ds.append(float(angles[k])*unit(v))
        if not ds:return z
        v=np.sum(ds,axis=0);v-=float(z@v)*z
        a=min(float(np.linalg.norm(v)),.25)
        return z if a<1e-10 else np.cos(a)*z+np.sin(a)*unit(v)
    def stimulus(self,q,f,angles):
        return np.array(q,copy=True) if f is None else interact(q,self.transport(f,angles),.55)
