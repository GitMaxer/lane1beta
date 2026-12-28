"""Matched-state antisymmetric temporal memory candidate (V.17).

Six of the existing eight exponential channels remain unchanged. Two
channels are repurposed as an intermediate trace m and slow interaction z.
Fixed circular shift is a permutation, not a trained matrix or extra state.
The symmetric counterpart changes only the sign in the interaction term.
This shadow module does not replace the real native LaplaceBank.
"""
from __future__ import annotations
import math
import torch


class TemporalOrderBank:
    def __init__(self, feature_dim, alphas, *, symmetric=False):
        if (type(feature_dim) is not int or feature_dim<2 or type(symmetric) is not bool
                or not isinstance(alphas,torch.Tensor) or alphas.shape!=(8,1,1)
                or alphas.dtype!=torch.float32 or alphas.device.type!='cpu'
                or not bool(torch.isfinite(alphas).all()) or not bool(((alphas>0)&(alphas<1)).all())):
            raise ValueError('eight finite stable CPU native decay modes required')
        self.feature_dim=feature_dim;self.alphas=alphas.detach().clone();self.symmetric=symmetric
        self.state=torch.zeros(8,1,feature_dim,dtype=torch.float32)

    @torch.no_grad()
    def step(self,x):
        if (not isinstance(x,torch.Tensor) or x.shape!=(1,self.feature_dim) or x.dtype!=torch.float32
                or x.device.type!='cpu' or not bool(torch.isfinite(x).all())):
            raise ValueError('finite native EC input required')
        # Index 3 is an ordinary leaky trace; repurpose channel 6 as the
        # slowly decaying interaction. Evaluate the OLD state before update.
        m=self.state[3];left=m*torch.roll(x,1,dims=-1);right=torch.roll(m,1,dims=-1)*x
        interaction=left+right if self.symmetric else left-right
        candidate=self.alphas*self.state+x.unsqueeze(0)
        candidate[6]=self.alphas[6]*self.state[6]+interaction
        if not bool(torch.isfinite(candidate).all()):raise ValueError('temporal state overflow')
        self.state=candidate
        return self.state

    def tensor_bytes(self):
        return self.state.numel()*self.state.element_size()+self.alphas.numel()*self.alphas.element_size()


def fit_readout(features,targets,*,ridge=.1,normalize=True):
    """Detached train-only shared linear readout with identical width/ridge."""
    if (features.ndim!=2 or targets.ndim!=2 or len(features)!=len(targets) or not len(features)
            or not torch.isfinite(features).all() or not torch.isfinite(targets).all()
            or type(normalize) is not bool or not math.isfinite(ridge) or ridge<=0):
        raise ValueError('invalid native observation fit')
    x=features.double();y=targets.double();mean=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-6) if normalize else torch.ones_like(mean)
    z=(x-mean)/sd;bias=y.mean(0)
    w=torch.linalg.solve(z.T@z+ridge*torch.eye(z.shape[1],dtype=z.dtype),z.T@(y-bias))
    return mean,sd,w,bias


def predict_readout(fit,features):
    mean,sd,w,bias=fit
    return ((features.double()-mean)/sd)@w+bias


def select_readout(features,targets,families,*,classification=False):
    """Group-fold training-only control; no holdout data accepted or used."""
    if len(families)!=len(features) or len(set(families))!=10 or type(classification) is not bool:
        raise ValueError('ten disjoint calibration families required')
    groups={f:i%5 for i,f in enumerate(sorted(set(families)))}
    candidates=[]
    for normalize in (False,True):
        for ridge in (.01,.1,1.,10.,100.):
            mistakes=0;ss=0.;n=0
            for k in range(5):
                tr=[i for i,f in enumerate(families) if groups[f]!=k];va=[i for i,f in enumerate(families) if groups[f]==k]
                fit=fit_readout(features[tr],targets[tr],ridge=ridge,normalize=normalize)
                pred=predict_readout(fit,features[va]);truth=targets[va]
                ss+=float((pred-truth).square().sum());n+=truth.numel()
                if classification:mistakes+=int(((pred>=0)!=(truth>=0)).sum())
            candidates.append(dict(normalize=normalize,ridge=ridge,cv_mse=ss/n,cv_mistakes=mistakes if classification else None))
    selected=min(candidates,key=lambda x:(x['cv_mistakes'] if classification else 0,x['cv_mse'],x['ridge'],x['normalize']))
    return fit_readout(features,targets,ridge=selected['ridge'],normalize=selected['normalize']),dict(selected=selected,grid=candidates)
