"""Very fast reduced-order trainer coordinate model for the full Flat cortex.

The native matrices are not simulated per token. Train only bounded group
coordinates that lift to existing FF/FB/REC slow synapses. Exact linear
restriction/prolongation for piecewise-constant group inputs; nonlinear
activation, routing and state recurrence are APPROXIMATE. No physiology,
chemistry, Mesh integration, local plasticity or learned unexportable layer.
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F

PATHS=('w_ff','w_fb','w_rec')

def _pool_matrix(w,post_groups,pre_groups):
    z,n,m=w.shape
    if n%post_groups or m%pre_groups:raise ValueError('Group partition must divide native geometry')
    # address modulo group is the fixed prolongation; group-average output.
    return w.reshape(z,n//post_groups,post_groups,m//pre_groups,pre_groups).sum((1,3))/(n//post_groups)

class LiftedPath(nn.Module):
    """Native W = anchor + cap * tanh(delta[group_post,group_pre])."""
    def __init__(self,synapses,groups,trust=.10):
        super().__init__()
        native=torch.stack([s.w_slow.detach().float() for s in synapses])
        mutable=torch.stack([s._mutable_weight_mask() for s in synapses])
        fast=torch.stack([s.w_fast.detach().float() for s in synapses])
        release=torch.stack([(s.u_syn*float(s.stp_gain)*s.mask).detach().float() for s in synapses])
        bounds=[s._slow_weight_bounds() for s in synapses]
        lo=native.new_tensor([v[0] for v in bounds])[:,None,None]
        hi=native.new_tensor([v[1] for v in bounds])[:,None,None]
        # Symmetric per-edge slack ensures representable bounds and row trust,
        # exact zero on absent/protected edges. No new topology or sign change.
        cap=torch.minimum((hi-native).clamp_min(0),(native-lo).clamp_min(0))
        cap=torch.minimum(cap,native.abs()*trust)*mutable
        self.z,self.n,self.m=native.shape
        self.g=groups;self.p=groups if self.m==self.n else self.m
        for name,value in [('base',native),('cap',cap),('mask',mutable),
                           ('effective_base',_pool_matrix((native+fast)*release,groups,self.p)),
                           ('effective_cap',_pool_matrix(cap*release,groups,self.p))]:
            self.register_buffer(name,value)
        self.delta=nn.Parameter(native.new_zeros(self.z,self.g,self.p))

    def matrix(self):
        return self.effective_base+self.effective_cap*self.delta.tanh()

    @torch.no_grad()
    def lift(self):
        d=self.delta.tanh().repeat(1,self.n//self.g,self.m//self.p)
        out=self.base+self.cap*d
        return torch.where(self.mask,out,self.base).detach().cpu().clone()

def connector_matrix(cortex,groups):
    """Exact fixed linear group projection of anatomical block connectors."""
    n=int(cortex.neurons_per_column);z=int(cortex.n_columns)
    if n%groups:raise ValueError('Invalid connector groups')
    first=cortex.w_router
    matrix=torch.zeros(z*groups,z*groups,device=first.device,dtype=torch.float32)
    for (src,dst),edge in sorted(cortex.inter_column_32x32.items()):
        sz=int(edge.block_size)
        # [target block, fanin block, src channel, dst channel]
        idx=edge.col_indices.to(first.device).long()
        w=edge.block_weights.to(first.device).float()
        r,k=idx.shape
        if w.shape!=(r,k,sz,sz):raise ValueError('Unexpected block geometry')
        loc=torch.arange(sz,device=first.device)
        si=(idx[...,None,None]*sz+loc[None,None,:,None])%groups
        di=(torch.arange(r,device=first.device)[:,None,None,None]*sz+loc[None,None,None,:])%groups
        linear=((dst*groups+di)*z*groups+(src*groups+si)).expand_as(w)
        matrix.reshape(-1).scatter_add_(0,linear.reshape(-1),w.reshape(-1)/(n//groups))
    return matrix

def compose_recurrent_operator(recurrent, feedback, connectors):
    """Combine the two linear recurrent routes in the reduced graph.

    C maps all zone activity to feedback input; R and F are zone-block
    native-coordinate matrices. K=.5 blockdiag(R)+.25 blockdiag(F) C.
    This is exact algebra, not bit-identical floating-point reassociation.
    The nonlinear state update remains sequential and differentiable.
    """
    z,g,k=recurrent.shape
    if k!=g or feedback.shape!=(z,g,g) or connectors.shape!=(z*g,z*g):
        raise ValueError("Invalid grouped recurrent geometry")
    # Compose in fp32 under AMP. Avoid repeatedly rounding a feedback route
    # inside every token; the subsequent actual GEMM may use Tensor Cores.
    with torch.autocast(device_type=recurrent.device.type,enabled=False):
        r=recurrent.float(); f=feedback.float(); c=connectors.float()
        diag=(r[:,:,None,:]*torch.eye(z,device=r.device,dtype=r.dtype)[:,None,:,None]).reshape(z*g,z*g)
        routed=torch.bmm(f,c.reshape(z,g,z*g)).reshape(z*g,z*g)
        return .5*diag+.25*routed


class GroupedExternalCortex(nn.Module):
    """Causal group-state recurrence using every existing cortical pathway.

    Native router coordinates and inter-column connections frozen; native
    transport weights learned through a bounded lifting. The state variable
    is expected activity, no spike raster, no physical ticks. Native output
    requires independent calibration/validation; not a physiological model.
    """
    def __init__(self,cortex,groups=64,trust=.10,target_rate=.02,recurrent_backend="factorized"):
        super().__init__()
        z=int(cortex.n_columns);n=int(cortex.neurons_per_column)
        if n%groups or not 0<target_rate<.5 or not 0<trust<=.1:raise ValueError('Invalid reduced configuration')
        if recurrent_backend not in ("factorized","composed"):
            raise ValueError("Unknown recurrent backend")
        self.recurrent_backend=recurrent_backend
        self.z=z;self.n=n;self.groups=groups;self.k=min(int(cortex.top_k_active),z)
        self.paths=nn.ModuleDict({p:LiftedPath([getattr(c,p) for c in cortex.columns],groups,trust) for p in PATHS})
        self.register_buffer('routing',cortex.w_router.detach().float().clone())
        self.register_buffer('routing_bias',cortex.homeostatic_expert_theta.detach().float().clone())
        self.register_buffer('connectors',connector_matrix(cortex,groups))
        # Fixed operating-point normalization, not independently learned
        # neuronal gains. Drive scale derived only from source-native bank.
        ff=self.paths['w_ff'].effective_base
        self.register_buffer('scale',(ff.norm(dim=-1)/math.sqrt(ff.shape[-1])).clamp_min(1e-4))
        self.logit_rate=math.log(target_rate/(1-target_rate))
    @classmethod
    def from_cortex(cls,cortex,**kwargs):return cls(cortex,**kwargs)
    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=64 or not x.is_floating_point():raise ValueError('expected fixed VSA afferent [B,T,64]')
        b,t,_=x.shape
        if not b or not t:raise ValueError('empty training window')
        f,r,back=[self.paths[p].matrix() for p in ('w_ff','w_rec','w_fb')]
        xf=x.float()
        gate_logits=xf@self.routing.T-self.routing_bias
        scores,ids=gate_logits.topk(self.k,dim=-1)
        route=torch.zeros_like(gate_logits).scatter(-1,ids,scores.softmax(-1))
        ff=torch.einsum('btd,zgd->btzg',xf,f)
        operator=compose_recurrent_operator(r,back,self.connectors) if self.recurrent_backend=="composed" else None
        state=ff.new_zeros(b,self.z,self.groups);activity=state
        acts=[]
        for i in range(t):
            if operator is None:
                fb=F.linear(activity.reshape(b,-1),self.connectors).reshape(b,self.z,self.groups)
                rd=torch.einsum('bzg,zng->bzn',activity,r)
                fd=torch.einsum('bzg,zng->bzn',fb,back)
                drive=(ff[:,i].float()+.25*fd.float()+.5*rd.float())/self.scale
            else:
                recurrent=F.linear(activity.reshape(b,-1),operator).reshape(b,self.z,self.groups)
                drive=(ff[:,i].float()+recurrent.float())/self.scale
            route_active=route[:,i].unsqueeze(-1)>0
            support=(xf[:,i].abs().sum(-1,keepdim=True)>0)|(activity.abs().sum((1,2),keepdim=False)>0).unsqueeze(-1)
            state=(.6*state+.4*drive.tanh())*route_active
            activity=torch.sigmoid(self.logit_rate+4*state)*route_active*support.unsqueeze(-1)
            acts.append(activity)
        return torch.stack(acts,dim=1),route

    @torch.no_grad()
    def candidate_slow_weights(self):
        lifted={k:v.lift() for k,v in self.paths.items()}
        return {z:{k:v[z].clone() for k,v in lifted.items()} for z in range(self.z)}
