"""M25 isolated native credit experiment. Real dendritic and somatic tick path.
Teacher is another physical receiver exposed to actual TRAIN sensor vector;
no class/axis IDs, classifier, direct Mesh or speech-logit write. We preserve
only actual local DendriticTree.learn; recipient Mesh receives somatic spikes.
"""
from hashlib import sha256
import numpy as np
import torch
from ziwago.config import USNeuronCfg
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh


def pin(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def unit(x):
    x=np.asarray(x,float);n=np.linalg.norm(x)
    if n<1e-12:return np.zeros_like(x)
    return x/n

def interaction(cue,z,gain=.75,*,field_scale=None):
    a=unit(cue);b=unit(z)
    if a.shape!=(64,) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):raise ValueError('finite cue and M')
    if np.linalg.norm(b)<1e-12:return np.concatenate((a,np.zeros_like(b)))
    if field_scale is not None:
        if not np.isfinite(field_scale) or field_scale<=0:raise ValueError('finite positive train-only field scale')
        b=b*min(float(np.linalg.norm(z))/field_scale,1.)
    return np.concatenate((np.sqrt(1-gain*gain)*a,gain*b))

class Receiver:
    def __init__(self,width,seed,*,teacher=False,n=64,centered=False):
        self.seed=seed;self.width=width;self.n=n
        # Sensory pathway and mesh share the same initial physical owner. The
        # teacher's second tree has distinct weights, not a copied decoder.
        self.trees=[DendriticTree(n,d,seed=seed+i+(1009 if teacher and i==1 else 0)) for i,d in enumerate((64,64+width))]
        for tree in self.trees:tree.center_basal_drive=centered
        self.pools=[USNeuronPool(n,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False)) for _ in self.trees]
        self.reset()
    def reset(self):
        for tree,pool in zip(self.trees,self.pools):tree.reset_state(1);pool.reset_state(1)
        self.mesh=CorticalSynapticMesh(2,self.n,seed=self.seed+3)
        self.zero=torch.zeros((1,self.n));self.spikes=[self.zero,self.zero];self.tick=0
    def theta(self):
        return tuple(pin(getattr(t,k)) for t in self.trees for k in ('mask','w_syn','alpha','w_branch_cascade','w_apical_gate'))+tuple(pin(getattr(self.mesh,k)) for k in ('zone_targets','zone_connection_weights','recurrent_targets','recurrent_connection_weights'))
    @torch.no_grad()
    def episode(self,cue,field,*,teacher_trace=None,eta=.005,ticks=16,amplitude=12.,credit="fep",capture=False,field_scale=None):
        self.reset();before=self.theta();x=[torch.from_numpy((amplitude*v).astype(np.float32))[None,:] for v in (unit(cue),interaction(cue,field,field_scale=field_scale))]
        if credit not in ("fep","event_trace"):raise ValueError("local credit mode")
        ss=[];ms=[];ds=[];energy=[];learn=[];evidence=[]
        trace=torch.zeros_like(self.zero)
        if teacher_trace is not None and np.asarray(teacher_trace).shape!=(ticks,self.n):raise ValueError('teacher physical event receipt')
        for t in range(ticks):
            gates=[tree.step(v,s) for tree,v,s in zip(self.trees,x,self.spikes)];self.spikes=[pool.step(.8*g,self.zero,self.zero).s for pool,g in zip(self.pools,gates)]
            result=self.mesh.integrate(torch.stack(self.spikes),torch.tensor([.5,.5]),None,t)
            if capture:evidence.append((self.trees[1]._last_branch_act.clone(),self.trees[1]._last_on.clone()))
            if teacher_trace is not None:
                target=torch.as_tensor(teacher_trace[t],dtype=torch.float32)[None,:]
                if credit=="fep":error=target-self.trees[1].somatic_prediction()
                else:
                    # Physical event error, causal time-local filter. Both terms
                    # are from somatic spikes, not mismatch of sigmoid units and
                    # refractory event count. Fixed lambda, no future teacher.
                    trace=.8*trace+.2*(target-self.spikes[1]);error=trace
                learn.append(self.trees[1].learn(error=error,x_in=x[1],eta=eta,f_mod=1.))
            ss.append(torch.stack(self.spikes).numpy().copy());ms.append(result.activity.numpy().copy());ds.append(torch.stack(gates).numpy().copy());energy.append(torch.stack([p.energy for p in self.pools]).numpy().copy())
        after=self.theta()
        if teacher_trace is None:assert before==after
        else:assert before[:5]==after[:5] and before[5]==after[5] and before[8:]==after[8:]
        assert self.mesh.total_updates==0 and self.mesh.total_steps==ticks
        result=dict(spikes=np.stack(ss),mesh=np.stack(ms),dendrite=np.stack(ds),atp=np.stack(energy),learn=float(sum(learn)),weight_changed=before!=after)
        if capture:result.update(evidence=tuple(evidence),input=x[1].clone(),theta=before)
        return result
