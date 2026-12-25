"""External, coarse-grained recurrent Mesh + native-layout SLL.

Consumes an external cortical surrogate's events on the *token* axis, not
physical ticks. Coordinates, sparse edges and only native trainable weights
are taken from a fixed receiver. Target neurons are pooled into deterministic
groups before winner competition. This commutation is approximate (max/mean
do not commute); native physics is neither simulated nor changed here.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


def _positive_rows(logits, mask):
    # finite normalized positive entries, exact zero where anatomy is absent
    e=logits.masked_fill(~mask,-torch.inf)
    safe=torch.where(mask.any(-1,keepdim=True),e,torch.zeros_like(e))
    p=safe.softmax(-1)*mask
    return p


class ReducedMeshReadout(nn.Module):
    """Only native mesh edge weights and SLL projector are optimized.

    A deterministic partition reduces recurrence from N cells to G groups.
    Native E and temporal bases are not learned or rebased. A single token
    aggregate is repeated in 4 rate coordinates (NOT four observed ticks).
    Actual receiver validation is mandatory before acceptance.
    """
    def __init__(self, mesh, loop, groups=64):
        super().__init__()
        self.z,self.n=int(mesh.n_zones),int(mesh.n_population)
        if not 1<=groups<=self.n or self.n%groups:
            raise ValueError('groups must divide native Mesh width')
        if loop.d_features!=516 or loop.mesh_population_size!=self.n or loop.temporal_bins!=4:
            raise ValueError('expected 516-D native coincidence-v1 feature layout')
        self.groups=int(groups); self.group_size=self.n//self.groups
        # Interleaved groups preserve all neuron addresses; geometry is fixed.
        group=torch.arange(self.n)%self.groups
        self.register_buffer('group',group)
        zw=mesh.zone_connection_weights.detach().float().clone()
        rw=mesh.recurrent_connection_weights.detach().float().clone()
        zt=mesh.zone_targets.detach().long().clone()
        rt=mesh.recurrent_targets.detach().long().clone()
        for w,t in [(zw,zt),(rw,rt)]:
            if w.shape!=t.shape or not torch.isfinite(w).all() or (w<0).any() or (t<0).any() or (t>=self.n).any():
                raise ValueError('invalid native sparse mesh')
            sums=w.sum(-1); valid=(sums==0)|((sums-1).abs()<2e-5)
            if not valid.all(): raise ValueError('native mesh rows must be normalized or empty')
        self.register_buffer('zone_targets',zt)
        self.register_buffer('recurrent_targets',rt)
        self.register_buffer('zone_mask',zw>0)
        self.register_buffer('rec_mask',rw>0)
        self.register_buffer('zone_base',zw)
        self.register_buffer('rec_base',rw)
        self.zone_logits=nn.Parameter(zw.clamp_min(1e-30).log())
        self.rec_logits=nn.Parameter(rw.clamp_min(1e-30).log())
        self.register_buffer('encoder',loop.mesh_vector_encoder.detach().float().clone())
        self.register_buffer('temporal',loop.temporal_encoder.detach().float().clone())
        if self.encoder.shape!=(self.n,256) or self.temporal.shape!=(256,128):
            raise ValueError('native E/T basis geometry mismatch')
        self.register_buffer('binding_basis',self.encoder.reshape(-1,128,256).sum(0))
        e=self.encoder.new_zeros(self.groups,256).index_add(0,group.to(self.encoder.device),self.encoder)
        self.register_buffer('group_encoder',e)
        ax=getattr(loop,'decoder_axis',None)
        self.register_buffer('decoder_axis',None if ax is None else ax.detach().float().clone())
        self.retention=max(.35,min(.92,float(mesh.base_retention))) # ACh=.5 reference
        self.rate_scale=float(loop.rate_feature_scale)
        self.projector=nn.Parameter(loop.w_projector.detach().float().clone())
        self.token_ids=list(loop.token_ids)
        if self.projector.shape!=(516,len(self.token_ids)):
            raise ValueError('projector/vocabulary mismatch')

    def native_mesh_weights(self):
        return _positive_rows(self.zone_logits,self.zone_mask),_positive_rows(self.rec_logits,self.rec_mask)

    def mesh_matrices(self):
        zone,rec=self.native_mesh_weights()
        zgroup=self.group[self.zone_targets]
        rgroup=self.group[self.recurrent_targets]
        # Sum actual source→target edges into each target group; divide by
        # group cardinality to represent a group-average activity.
        zmap=zone.new_zeros(self.z,self.n,self.groups).scatter_add(-1,zgroup,zone)/self.group_size
        rsrc=rec.new_zeros(self.n,self.groups).scatter_add(-1,rgroup,rec)
        rmap=rec.new_zeros(self.groups,self.groups).index_add(0,self.group,rsrc)/self.group_size
        return zmap,rmap

    def features(self,activity,gates,afferents,*,role_trace=None,role_present=None):
        """Optional annotated-input role gate on the *approximated token bins*.

        This does not claim that a token aggregate is a native Mesh trace.
        For exact replay use trace_role_geometry with observed physical bins.
        By default this function preserves the Wave-6 path unchanged.
        """
        if role_present is not None and role_trace is None:
            raise ValueError("Role presence requires an explicit trace")
        if activity.ndim!=4 or activity.shape[2] != self.z or activity.shape[3] not in (self.n,self.groups):
            raise ValueError('expected [B,T,Z,N] cortical surrogate event mass')
        b,t=activity.shape[:2]
        if role_trace is not None:
            if role_present is None:
                role_present=torch.ones(b,t,device=activity.device,dtype=torch.bool)
            if (role_present.shape!=(b,t) or role_present.dtype!=torch.bool
                    or role_present.device!=activity.device):raise ValueError('Role presence must match token lanes')
        if gates.shape!=(b,t,self.z):
            raise ValueError('router must match [B,T,Z]')
        if afferents.shape==(b,t,64):
            afferents=afferents.unsqueeze(2).expand(-1,-1,self.z,-1)
        if afferents.shape!=(b,t,self.z,64):
            raise ValueError('afferents must have native 64 coordinates')
        zm,rm=self.mesh_matrices()
        # zmap multiplication can use GPU Tensor Cores under autocast.
        # No per-edge expansion over all tokens, no native Mesh tick calls.
        width=activity.shape[-1]
        if width==self.groups and width!=self.n:
            zm=zm.reshape(self.z,self.group_size,self.groups,self.groups).sum(1)
        act=activity.clamp_min(0).transpose(0,2).transpose(1,2).reshape(self.z,b*t,width)
        proj=torch.bmm(act,zm.to(act)).reshape(self.z,b,t,self.groups).permute(1,2,0,3)
        proj=(proj.float()*gates.float().clamp_min(0).unsqueeze(-1))
        rm=rm.float()
        prev=proj.new_zeros(b,self.groups)
        hist=proj.new_zeros(b,64)
        fs=[]; masks=[]; mass_history=[]; token_bins=[]
        # Token recurrence, not a physical dwell clock.
        for i in range(t):
            best,winner=proj[:,i].max(dim=1)
            rec=self.retention*(.85*prev+.15*(prev@rm))
            fresh=(best>0)&(best>=rec)
            prev=torch.maximum(best,rec).clamp(0,2)
            fresh_any=fresh.any(-1,keepdim=True)
            selected=torch.where(fresh,best,torch.zeros_like(best))
            mass=selected.new_zeros(b,self.z).scatter_add(1,winner,selected)*self.group_size
            u=F.normalize((mass.unsqueeze(-1)*afferents[:,i].float()).sum(1),dim=-1,eps=1e-6)
            prior=torch.where((u.abs().sum(-1,keepdim=True)>0)&fresh_any,hist,torch.zeros_like(hist))
            hist=F.normalize(u+prior.roll(1,dims=-1),dim=-1,eps=1e-6)
            bind=F.normalize((torch.cat((u,prior),-1)@self.binding_basis.float()).square(),dim=-1,eps=1e-6)
            bins=prev@self.group_encoder.float()
            pop=F.normalize(bins@self.temporal.float(),dim=-1,eps=1e-6)
            if role_trace is not None:
                token_bins.append(bins)
            rate=prev.mean(-1,keepdim=True)*self.rate_scale
            f=torch.cat((u,hist,bind,pop,rate.expand(-1,4)),dim=-1)
            f=torch.where(fresh_any,f,torch.zeros_like(f))
            hist=torch.where(fresh_any,hist,torch.zeros_like(hist))
            # Native _event_code consumes the previous committed history block.
            # A present role attenuates that block by .25. Keep the unattenuated
            # f for the batched gate, but carry the attenuated history forward.
            if role_trace is not None:
                hist=torch.where(role_present[:,i,None],hist*.25,hist)
            fs.append(f);masks.append(fresh_any.squeeze(-1));mass_history.append(mass)
        f=torch.stack(fs,dim=1); mask=torch.stack(masks,dim=1)
        if role_trace is not None:
            from ziwago.cognition.language.trace_role_geometry import RoleTraceBatch, apply_native_role_gate
            approximate_bins=torch.stack(token_bins,dim=1).unsqueeze(-2)
            f=apply_native_role_gate(f,RoleTraceBatch(approximate_bins,mask,role_trace,role_present=role_present),
                                     normalize_population=False)
        if self.decoder_axis is not None:
            axis=self.decoder_axis.float()
            f=f-(f@axis).unsqueeze(-1)*axis
        return f,mask,torch.stack(mass_history,dim=1)

    def forward(self,activity,gates,afferents):
        f,mask,mass=self.features(activity,gates,afferents)
        return f@self.projector, f, mask, mass

    @torch.no_grad()
    def project_native_(self):
        # Native decoder uses unit nonzero columns. Preserve exact zero columns.
        norms=self.projector.norm(dim=0,keepdim=True)
        self.projector.div_(norms.clamp_min(1e-12))

    def candidates(self):
        zone,rec=self.native_mesh_weights()
        return {'mesh':{'zone_connection_weights':zone.detach().cpu().clone(),
                        'recurrent_connection_weights':rec.detach().cpu().clone()},
                'decoder_sll':{'w_projector':self.projector.detach().cpu().clone()}}
