"""I-04: isolated temporal readout probe, never calls host learning or action.
The original SpikingLanguageLoop feature extractor is reused; only a separate
linear head is fitted. This is not a production language decoder.
"""
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from ..cortex.spiking_language import SpikingLanguageLoop


def population_features(loop, frames, ticks, *, binary=False, mode='ordered'):
    x=np.asarray(frames)
    t=np.asarray(ticks)
    if (x.ndim!=2 or x.shape[0]<1 or x.shape[1]!=loop.mesh_population_size
        or not np.isfinite(x).all() or t.shape!=(len(x),)
        or not np.issubdtype(t.dtype,np.integer) or np.any(np.diff(t)!=1)):
        raise ValueError('expected finite [time,population] and consecutive integer ticks')
    if binary and not np.all((x==0)|(x==1)):raise ValueError('nonbinary SCCO population')
    if mode=='mean':x=np.broadcast_to(x.mean(axis=0),x.shape)
    elif mode=='reverse':x=x[::-1]
    elif mode!='ordered':raise ValueError('unknown temporal probe mode')
    out=SimpleNamespace(zone_event_frames=tuple(SimpleNamespace(tick_id=int(i),mesh_activity=torch.tensor(row.copy(),dtype=torch.float32).unsqueeze(0)) for i,row in zip(t,x)))
    return loop.cortical_features(out).detach().clone()


class TemporalProbe:
    def __init__(self,width,token_ids,seed=19):
        ids=tuple(token_ids)
        if type(width) is not int or width<1 or len(ids)<2 or len(set(ids))!=len(ids) or any(type(i) is not int for i in ids):raise ValueError('invalid probe configuration')
        self.tokens=ids
        self.loop=SpikingLanguageLoop(SimpleNamespace(neurons_per_column=width,n_columns=1),seed=seed)
        self.weights=None
    def features(self,frames,ticks,**kwargs):
        return population_features(self.loop,frames,ticks,**kwargs)
    def fit(self,features,targets,steps=250,lr=.08,l2=.001):
        x=torch.as_tensor(features,dtype=torch.float32).detach(); y=list(targets)
        if x.ndim!=2 or x.shape!=(len(y),self.loop.d_features) or not len(y) or not bool(torch.isfinite(x).all()) or set(y)!=set(self.tokens):raise ValueError('invalid training features or missing class')
        self.weights=fit_linear(x,[self.tokens.index(i) for i in y],len(self.tokens),steps,lr,l2)
        return self
    def logits(self,features):
        x=torch.as_tensor(features,dtype=torch.float32)
        if self.weights is None:raise RuntimeError('unfitted probe')
        if x.shape[-1]!=self.weights.shape[0] or not bool(torch.isfinite(x).all()):raise ValueError('invalid features')
        return x@self.weights


def fit_linear(x,y,classes,steps=250,lr=.08,l2=.001):
    x=torch.as_tensor(x,dtype=torch.float32).detach(); y=torch.as_tensor(y,dtype=torch.long)
    if x.ndim!=2 or y.shape!=(len(x),) or not len(x) or not bool(torch.isfinite(x).all()) or set(y.tolist())!=set(range(classes)):raise ValueError('invalid labeled training matrix')
    w=torch.zeros(x.shape[1],classes,requires_grad=True)
    opt=torch.optim.Adam([w],lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad(); loss=F.cross_entropy(x@w,y)+l2*w.square().sum();loss.backward();opt.step()
    return w.detach().clone()


def metrics(logits,labels):
    x=torch.as_tensor(logits); y=torch.as_tensor(labels,dtype=torch.long)
    if x.ndim!=2 or y.shape!=(len(x),) or not len(x) or not bool(torch.isfinite(x).all()):raise ValueError('invalid evaluation')
    p=x.argmax(dim=1);correct=p==y
    return dict(n=len(y),accuracy=float(correct.float().mean()),balanced_accuracy=float(torch.stack([correct[y==k].float().mean() for k in sorted(set(y.tolist()))]).mean()),loss=float(F.cross_entropy(x,y)),confusion=[[int(((y==i)&(p==j)).sum()) for j in range(x.shape[1])] for i in range(x.shape[1])])
