"""Differentiable, batched reduced-order Flat cortical recurrence.

This is NOT native physiological parity. Every learned parameter is a native
FF/FB/REC slow-weight element; routing, inter-column blocks, dendritic tree,
inhibitory anatomy and operating-point chemistry are copied from the receiver.
The surrogate advances independent lanes, not a live clock. See omitted
mechanisms and actual native validation before interpreting any candidate.
"""
from __future__ import annotations
import math
import torch
from torch import nn

OMISSIONS = ('live ATP/Ado and all chemistry evolution',
             'STP/u_syn and fast weight evolution', 'OU and Poisson randomness (expected background only)',
             'actual CA3/SON/workspace broadcast unless explicitly supplied',
             'astrocyte and ephaptic evolution', 'precise idle rehydration',
             'metabolic latch and pathology')


def _spike(v, slope=2.):
    soft=torch.sigmoid(v/slope)
    return (v>0).to(v)+(soft-soft.detach())


class ColumnSurrogate(nn.Module):
    """x [B,T,64] -> (binary STE activity [B,T,Z,N], gates [B,T,Z])."""
    def __init__(self,cortex,*, chemistry=None,life=None,max_relative_row_delta=.10):
        super().__init__()
        cols=cortex.columns; self.z=len(cols); self.n=cols[0].pyr.n
        self.d=cols[0].w_ff.n_pre; self.k=int(cortex.top_k_active)
        self.max_relative_row_delta=float(max_relative_row_delta)
        if not 0<self.max_relative_row_delta<=1:raise ValueError('Invalid native trust region')
        if self.d!=64 or any(c.pyr.n!=self.n for c in cols):raise ValueError('Expected homogeneous 64-D native cortical afferents')
        def buf(name,v):self.register_buffer(name,v.detach().clone())
        def stack(values):return torch.stack([x.detach().float() for x in values])
        def scalar(values):return torch.tensor(values,dtype=torch.float32,device=cols[0].pyr.v_s.device).view(1,self.z,1)
        self.bounds={}; self.pdsr={}
        for path in ('w_ff','w_fb','w_rec'):
            syn=[getattr(c,path) for c in cols]
            slow=stack([s.w_slow for s in syn]); self.register_parameter(path,nn.Parameter(slow.clone()))
            buf(path+'_anchor',slow); buf(path+'_mutable',torch.stack([s._mutable_weight_mask() for s in syn]))
            buf(path+'_mask',torch.stack([s.mask for s in syn]));buf(path+'_fast',stack([s.w_fast for s in syn]))
            buf(path+'_release',stack([s.u_syn*float(s.stp_gain) for s in syn]));
            bounds=[s._slow_weight_bounds() for s in syn]; self.bounds[path]=bounds
            self.pdsr[path]=[max(4,int(s.block_size)) if s.enable_block_sparse else 0 for s in syn]
            buf(path+'_lo',scalar([b[0] for b in bounds]));buf(path+'_hi',scalar([b[1] for b in bounds]))
        buf('router',cortex.w_router);buf('router_theta',cortex.homeostatic_expert_theta)
        lag=cortex.lag_plv_router; self.router_ptr=int(lag.ptr); self.router_ring_len=int(lag.ring_len)
        for field in ('phase_ring','rate_ring','ema_im_sum','ema_abs_im_sum','ema_im_sq_sum','directed_transfer_matrix','intrinsic_omega','axonal_delays_ms'):
            buf('lag_'+field,getattr(lag,field))
        buf('lag_offdiag',~torch.eye(self.z,dtype=torch.bool,device=self.router.device))
        la=torch.zeros(self.z,dtype=torch.float32,device=self.router.device);la[list(cortex._last_active_ids)]=1.;buf('initial_active_ids',la)
        # Native block sparse connector contraction without densification.
        edge=list(sorted(cortex.inter_column_32x32.items()))
        if not edge:raise ValueError('Native inter-column anatomy missing')
        buf('edge_src',torch.tensor([a for (a,b),c in edge],device=self.router.device));buf('edge_dst',torch.tensor([b for (a,b),c in edge],device=self.router.device))
        buf('edge_indices',torch.stack([c.col_indices for _,c in edge]));buf('edge_weights',stack([c.block_weights for _,c in edge]));self.block=edge[0][1].block_size
        for name in ('w_pv','w_pv_in','w_sst_in','w_vip_in','ff_layer_gain','fb_layer_gain'):
            data=stack([getattr(c,name) for c in cols]);buf(name,data.squeeze(1) if name.endswith('_layer_gain') else data)
        for name in ('v_s','v_d','v_a','theta','theta_base','refr','ca','r_ip','energy','ado_i','allo','m_gate','m_baseline'):
            buf('initial_'+name,stack([getattr(c.pyr,name)[0] for c in cols]))
        buf('initial_spikes',stack([c._last_s[0] for c in cols]));
        for name in ('v_vip','vip','v_sst','v_pv'):
            buf('initial_'+name,stack([getattr(c,name) for c in cols]))
        for field in ('g_l','g_d','g_a','c_m','e_l','e_exc','e_cl','e_k','tau_d','tau_d_apical','mg','theta','refractory','tau_adapt','beta_adapt','tau_ca','k_atp','k_girk','allo_gain','ado_theta_gain','hist_theta_gain'):
            buf('cfg_'+field,scalar([float(getattr(c.pyr.cfg,field)) for c in cols]))
        dt=[float(c.pyr.cfg.dt) for c in cols]
        if any(t!=1 for t in dt):raise ValueError('Only native one-ms ticks supported')
        for field,default in [('target_spike_rate',.03),('theta_homeostasis_limit',32.),('theta_homeostasis_gain',.15),('theta_homeostasis_tau_ms',1.),('background_poisson_hz',12.),('background_event_conductance',.08)]:
            buf('cfg_'+field,scalar([float(getattr(c.pyr.cfg,field,default)) for c in cols]))
        buf('rise_cap',scalar([float(getattr(c.pyr,'basal_rise_cap_ms',20.)) for c in cols]))
        buf('met_gain',scalar([float(c.pyr.met_gain) for c in cols]));buf('zone_gradient',scalar([float(c.zcfg.g) for c in cols]))
        buf('sst_kd',scalar([float(c.kd_vip) for c in cols]));buf('sst_hill',scalar([float(c.n_vip_hill) for c in cols]))
        buf('last_resid',scalar([float(getattr(c,'_last_resid',0.)) for c in cols]))
        # Native dendritic topology and dynamic operating state, not learned aux.
        dend=[c.dendrite for c in cols]
        buf('tree_w',stack([d.w_syn*d._branch_affinity(d.w_syn.device,d.w_syn.dtype) for d in dend]))
        buf('tree_cascade',stack([d.w_branch_cascade for d in dend]));buf('tree_alpha',stack([d.alpha for d in dend]));buf('tree_apical',stack([d.w_apical_gate for d in dend]))
        for field in ('branch_v','plateau','bap_time'):
            buf('initial_'+field,stack([getattr(d,field)[0] for d in dend]))
        for field in ('theta_ca','plateau_ms','bac_window','theta_drop'):
            buf('tree_'+field,scalar([float(getattr(d,field)) for d in dend]).unsqueeze(-1))
        buf('tree_center',scalar([float(bool(getattr(d,'center_basal_drive',False))) for d in dend]).unsqueeze(-1));buf('tree_deep',scalar([float(d.enable_deep_7level) for d in dend]))
        # Per-zone frozen chemical operating point. Prefer actual last context,
        # then supplied current owner chemistry values for initial unstepped core.
        state=getattr(chemistry,'state',getattr(chemistry,'s',None))
        def context(c,key,default):
            ctx=getattr(c,'_mod_ctx',{}) or {}
            return float(ctx.get(key,getattr(state,key,default)))
        for key,default in [('ach',.5),('ne',.3),('snr_boost',1.),('d1_nmda_boost',1.),('d2_flexibility',0.),('alpha2a_tonus',0.),('alpha2a_reference_tonus',0.),('column_alpha2a_enabled',1.),('network_reset',0.),('a1_gain',1.),('scco_basal_gain',1.),('scco_apical_gain',1.),('p_rel',1.),('nmda_gain',1.),('vth_shift',0.),('histamine',0.),('gaba_tonic',1.),('disinhibition',0.),('scco_rate_scale',1.),('rate_ceiling',1.),('scco_ca_scale',1.)]:
            buf('chem_'+key,scalar([context(c,key,default) for c in cols]))
        self.chemical_source='last_native_context_or_receiver_state_or_documented_defaults'
        self.has_life_snapshot=life is not None
        if life is not None:
            from ..organism.integrated import resample
            buf('default_routing_bias',resample(life.ast_priority,self.z)-.5)
            buf('default_broadcast',resample(life.broadcast,self.n)*float(life.cfg.broadcast_gain))
        else:
            buf('default_routing_bias',self.router.new_zeros(self.z));buf('default_broadcast',self.router.new_zeros(self.n))
        self.chemical_context_zones=sum(bool(getattr(c,'_mod_ctx',{})) for c in cols)
        self.chemical_state_supplied=state is not None
        self.omissions=OMISSIONS

    @classmethod
    def from_cortex(cls,cortex,**kwargs):return cls(cortex,**kwargs)

    def _constrained(self,path):
        v=getattr(self,path);base=getattr(self,path+'_anchor');mutable=getattr(self,path+'_mutable')
        lo=getattr(self,path+'_lo').squeeze(0).unsqueeze(-1);hi=getattr(self,path+'_hi').squeeze(0).unsqueeze(-1)
        d=(v.clamp(lo,hi)-base)*mutable
        # Trust-region per postsynaptic row, protect scaffold/pinned and zero mask.
        cap=base.norm(dim=-1,keepdim=True)*self.max_relative_row_delta
        d=d*(cap/d.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1.)
        return base+d

    @torch.no_grad()
    def project_native_constraints_(self):
        for path in ('w_ff','w_fb','w_rec'):getattr(self,path).copy_(self._constrained(path))

    @torch.no_grad()
    def candidate_slow_weights(self):
        values={p:self._constrained(p).detach().cpu() for p in ('w_ff','w_fb','w_rec')}
        return {i:{p:w[i].clone() for p,w in values.items()} for i in range(self.z)}

    def _effective(self,path):
        return ((self._constrained(path)+getattr(self,path+'_fast'))*getattr(self,path+'_mask')*getattr(self,path+'_release'))

    def _pdsr(self,path,drive,va):
        hint=(va.detach()-self.cfg_e_l)/20
        for size in set(self.pdsr[path]):
            if not size:continue
            if self.n%size:raise ValueError("Unsupported partial PDSR tiles")
            gate=hint.reshape(*hint.shape[:-1],self.n//size,size).amax(-1)>=-.25
            gate=gate.repeat_interleave(size,dim=-1)
            selected=torch.tensor([v==size for v in self.pdsr[path]],device=drive.device).view(1,self.z,1)
            drive=drive*torch.where(selected,gate,True)
        return drive

    def _feedback(self,s):
        # [B,E,R,K,32] -> [B,E,R,32], then scatter-add to receiver zone.
        b=s.shape[0]; src=s[:,self.edge_src].reshape(b,len(self.edge_src),self.n//self.block,self.block)
        e=torch.arange(len(self.edge_src),device=s.device)[:,None,None]
        gathered=src[:,e,self.edge_indices,:]
        y=torch.einsum('berki,erkio->bero',gathered,self.edge_weights).reshape(b,len(self.edge_src),self.n)
        return s.new_zeros(b,self.z,self.n).index_add(1,self.edge_dst,y)

    def forward(self,x,*,route_override=None,feedback_override=None,broadcast=None,routing_bias=None,route_lock_ticks=0,adapt_router=True,return_diagnostics=False):
        if x.ndim!=3 or x.shape[-1]!=self.d or not x.is_floating_point():raise ValueError('Expected [B,T,64] afferents')
        if not torch.isfinite(x).all():raise ValueError('Invalid afferents')
        B,T,_=x.shape
        if T<1 or B<1:raise ValueError('Empty lanes')
        if route_override is not None and (route_override.shape!=(B,T,self.z) or not torch.isfinite(route_override).all()):raise ValueError('Invalid route override')
        if feedback_override is not None and feedback_override.shape!=(B,T,self.z,self.n):raise ValueError('Invalid feedback override')
        if broadcast is not None and broadcast.shape!=(B,T,self.n):raise ValueError('Invalid workspace broadcast')
        if routing_bias is not None and routing_bias.shape!=(B,T,self.z):raise ValueError('Invalid routing bias')
        if type(route_lock_ticks) is not int or route_lock_ticks<0:raise ValueError('Invalid dwell lock length')
        ff,fb,rec=(self._effective(p) for p in ('w_ff','w_fb','w_rec'))
        def init(n):return getattr(self,'initial_'+n).unsqueeze(0).expand(B,*getattr(self,'initial_'+n).shape)
        vs,vd,va,theta,tbase,refr,ca,rip,s=(init(n) for n in ('v_s','v_d','v_a','theta','theta_base','refr','ca','r_ip','spikes'))
        energy,ado,allo,mgate,mbase=(init(n) for n in ('energy','ado_i','allo','m_gate','m_baseline'))
        vvip,vip,vsst,vpv=(init(n) for n in ('v_vip','vip','v_sst','v_pv'))
        branch,plateau,bap=(init(n) for n in ('branch_v','plateau','bap_time'))
        # Per-lane native lag-PLV state. The live router itself detaches rates.
        phase=self.lag_phase_ring.unsqueeze(0).expand(B,-1,-1).clone(); rates=self.lag_rate_ring.unsqueeze(0).expand(B,-1,-1).clone()
        im=self.lag_ema_im_sum.unsqueeze(0).expand(B,-1,-1).clone(); ab=self.lag_ema_abs_im_sum.unsqueeze(0).expand(B,-1,-1).clone(); sq=self.lag_ema_im_sq_sum.unsqueeze(0).expand(B,-1,-1).clone(); dtf=self.lag_directed_transfer_matrix.unsqueeze(0).expand(B,-1,-1).clone()
        last_active=init('active_ids');rt_theta=self.router_theta.unsqueeze(0).expand(B,-1).clone(); ptr=self.router_ptr
        src,dst=torch.where(self.lag_offdiag); lag_tau=self.lag_axonal_delays_ms[src,dst].long()
        spikes=[];gates=[];diagnostics=[]; locked_ids=None
        A=self.chem_ach;N=self.chem_ne;d1=self.chem_d1_nmda_boost
        # Vectorized exact afferent_gain() formula, no device-to-host sync.
        nic=(1+.35*A)*(1+.04*(self.chem_snr_boost-1.25).clamp_min(0))
        pfc=self.zone_gradient>=.7
        rec_gain=((1-.35*A.clamp(max=1))*(1+.15*(d1-1.3).clamp_min(0)*pfc)*(1-.25*self.chem_d2_flexibility)*(1-.5*self.chem_network_reset)+pfc*self.chem_column_alpha2a_enabled*(self.chem_alpha2a_tonus-self.chem_alpha2a_reference_tonus)).clamp_min(.15)
        bg_rate=self.cfg_background_poisson_hz*(.75+.5*self.zone_gradient.clamp(0,1))*(.7+.6*A).clamp(.25,1.8)*(1-.55*(1-energy))*(1-.65*ado).clamp(.15,1)*(.45+.55*energy).clamp(.25,1)/1000
        bg=bg_rate.clamp(0,.25)*self.cfg_background_event_conductance
        for ti in range(T):
            u=x[:,ti]; u=torch.where(u.abs()>1e-6,u,torch.zeros_like(u))
            with torch.no_grad():
                rate=s.detach().mean(-1); centered=rate-rate.mean(-1,keepdim=True)
                now=phase[:,(ptr-1)%self.router_ring_len]+self.lag_intrinsic_omega+2*math.pi*.015*torch.tanh(centered*6)
                now=now-now.mean(-1,keepdim=True);phase[:,ptr]=now;rates[:,ptr]=centered
                delayed=(ptr-lag_tau).remainder(self.router_ring_len).long(); imag=torch.sin(now[:,dst]-phase[:,delayed,src]);
                im[:,src,dst]=.92*im[:,src,dst]+.08*imag;ab[:,src,dst]=.92*ab[:,src,dst]+.08*imag.abs();sq[:,src,dst]=.92*sq[:,src,dst]+.08*imag.square()
                tr=(rates[:,delayed,src]*centered[:,dst]).abs();dtf[:,src,dst]=.92*dtf[:,src,dst]+.08*tr;ptr=(ptr+1)%self.router_ring_len
                dw=((12.5*im.square()-sq).clamp_min(0)/(12.5*ab.square()-sq).clamp_min(1e-6)).clamp(0,1)*self.lag_offdiag
                causal=dw*(.5+.5*torch.tanh(dtf*10));cb=.45*torch.einsum('bz,bzj->bj',last_active,causal)
            if route_override is None:
                logits=u@self.router.T-rt_theta+cb
                logits=logits+(self.default_routing_bias if routing_bias is None else routing_bias[:,ti])
                if route_lock_ticks and ti%route_lock_ticks and locked_ids is not None:
                    idx=locked_ids; vals=logits.gather(-1,idx)
                else:
                    vals,idx=logits.topk(self.k,dim=-1);locked_ids=idx
                gate=torch.zeros_like(logits).scatter(-1,idx,vals.softmax(-1))
            else:gate=route_override[:,ti]
            last_active=(gate.detach()>0).float()
            if adapt_router:rt_theta=rt_theta+.015*(last_active-self.k/self.z)
            active=gate.unsqueeze(-1)>0; active4=active.unsqueeze(-1)
            # Native dormant local recurrence clears immediately, edge still sees prior event.
            xs=self._feedback(s) if feedback_override is None else feedback_override[:,ti]
            xs=xs+(self.default_broadcast if broadcast is None else broadcast[:,ti,None,:])
            xs=torch.where(xs.abs()>1e-6,xs,torch.zeros_like(xs))
            direct_ff=torch.einsum('bd,znd->bzn',u,ff)
            direct_fb=torch.einsum('bzd,znd->bzn',xs,fb)
            direct_rec=torch.einsum('bzd,znd->bzn',s,rec)
            direct_ff=self._pdsr('w_ff',direct_ff,va);direct_fb=self._pdsr('w_fb',direct_fb,va);direct_rec=self._pdsr('w_rec',direct_rec,va)
            gam=direct_ff.clamp_min(0)*4*nic*self.ff_layer_gain+bg
            gnm=direct_fb.clamp_min(0)*self.fb_layer_gain*(1+.10*(d1-1.3).clamp_min(0))
            grec=direct_rec*rec_gain
            # Frozen native 7-branch tree; exact deterministic equations for its
            # local recurrence, including branch plateau and recent bAP gate.
            branch_in=torch.einsum('bd,zkd->bzk',u,self.tree_w)
            cascade=torch.einsum('bzk,zjk->bzj',branch_in.tanh(),self.tree_cascade)
            branch_in=torch.where(self.tree_deep.bool(),cascade,branch_in)
            vv=branch_in.unsqueeze(-2)
            new_branch=branch*math.exp(-.1)+(vv*60-70)*(1-math.exp(-.1))
            new_bap=torch.where(s>0,torch.ones_like(bap),bap+1)
            th=self.tree_theta_ca-torch.where(new_bap.unsqueeze(-1)<self.tree_bac_window,self.tree_theta_drop,0.)-((va+70)/30).clamp(-1,1.5).unsqueeze(-1)*self.tree_apical*6
            mgbranch=1/(1+(1/3.57)*torch.exp(-.062*new_branch))
            new_plateau=torch.where(new_branch>th,self.tree_plateau_ms,(plateau-1).clamp_min(0))
            tree=(torch.sigmoid(vv-th/50)*(1+1.5*mgbranch+2*(new_plateau>0))-self.tree_center*torch.sigmoid(-th/50)*(1+1.5*mgbranch)).clamp_min(0)
            tree=(tree*self.tree_alpha).sum(-1); tree=torch.where(self.tree_deep.bool(),8*torch.tanh(.18*tree+.025*tree.square()),tree.clamp(0,8))
            gam=(gam+tree)*self.chem_a1_gain*self.chem_scco_basal_gain
            grec=grec*self.chem_a1_gain*self.chem_scco_basal_gain
            # All native interneuron populations retained with lane-local state.
            vi=s[...,:vvip.shape[-1]].mean(-1,keepdim=True)*.4+.35*gate.unsqueeze(-1)+.6*A
            new_vvip=vvip*.85+vi*.25; vips=_spike(new_vvip-.45,.2);new_vvip=new_vvip*(1-vips*.5)
            new_vip=vip*.8+.2*(.5*vips+.5*new_vvip.clamp(0,1.5))
            sstgate=1/(1+(new_vip.mean(-1,keepdim=True)/self.sst_kd).pow(self.sst_hill))
            sstdrive=torch.einsum('bzn,zsn->bzs',gnm,self.w_sst_in)*.15-torch.einsum('bzv,zvs->bzs',new_vip,self.w_vip_in)*.4
            new_vsst=(vsst*.88+sstdrive*.2).clamp_min(0);sst=new_vsst*sstgate
            gsst=torch.einsum('bzs,zsn->bzn',sst,self.w_sst_in)*sstgate
            gnm=gnm*sstgate*self.chem_scco_apical_gain
            pv=torch.einsum('bzn,znp->bzp',s,self.w_pv).clamp_min(0);new_vpv=vpv*.8+pv*.3
            top=s.topk(max(1,int(.3*self.n)),dim=-1).indices;spared=torch.ones_like(s).scatter(-1,top,0)
            ei=(1+.5*self.last_resid)*(1-.3*self.chem_disinhibition.clamp(0,1))
            gp=(torch.einsum('bzp,zpn->bzn',pv,self.w_pv_in)*spared*ei).clamp(0,5);gsst=(gsst*ei).clamp(0,5)
            # Reduced deterministic three-compartment membrane with frozen chemistry.
            gff=(gam+grec*.5).clamp_min(0)*self.chem_p_rel
            gdt=self.cfg_g_l+self.cfg_g_d+gff;dinf=(self.cfg_g_l*self.cfg_e_l+self.cfg_g_d*vs+gff*self.cfg_e_exc)/gdt.clamp_min(1e-6)
            tau=torch.where(dinf>vd,torch.minimum(self.rise_cap,self.cfg_tau_d),self.cfg_tau_d)
            nd=(dinf+(vd-dinf)*torch.exp(-gdt/(self.cfg_c_m*tau))).clamp(-100,40)
            block=1/(1+(self.cfg_mg/3.57)*torch.exp(-.062*va));gfe=gnm.clamp_min(0)*(.2+.8*self.chem_nmda_gain*block)
            gst=gsst*self.chem_gaba_tonic;gat=self.cfg_g_l+self.cfg_g_a+gfe+gst
            ainf=(self.cfg_g_l*self.cfg_e_l+self.cfg_g_a*vs+gfe*self.cfg_e_exc+gst*self.cfg_e_cl)/gat.clamp_min(1e-6)
            na=(ainf+(va-ainf)*torch.exp(-gat/(self.cfg_c_m*self.cfg_tau_d_apical))).clamp(-100,40)
            gin=gp*self.chem_gaba_tonic*(1+self.cfg_allo_gain*allo);met=self.met_gain*(self.cfg_k_atp*(1-energy).square()+self.cfg_k_girk*ado)
            nm=mgate+(torch.sigmoid((vs+45)/8)-mgate)/80;nmb=mbase+(nm-mbase)/400
            gpcr=.08/(1+A/.5)*(nm-nmb).clamp_min(0)+.08*ca*(1-self.chem_histamine/(self.chem_histamine+.4))*torch.maximum(torch.ones_like(A),self.chem_rate_ceiling-.3)
            gt=self.cfg_g_l+self.cfg_g_d+self.cfg_g_a+gin+met+gpcr
            vinf=(self.cfg_g_l*self.cfg_e_l+self.cfg_g_d*nd+self.cfg_g_a*na+gin*self.cfg_e_cl+(met+gpcr)*self.cfg_e_k+1.5)/gt.clamp_min(1e-6)
            nv=vinf+(vs-vinf)*torch.exp(-gt/self.cfg_c_m)
            offset=-self.chem_vth_shift-1.5*A-4*torch.tanh((na+60).clamp_min(0)/15)+self.cfg_ado_theta_gain*ado-self.cfg_hist_theta_gain*self.chem_histamine
            event=_spike(nv-theta-offset)*(refr<=0)*active
            reset=torch.where(theta>=self.cfg_e_l,(theta-self.cfg_e_l)*.5,nv-torch.minimum(theta,self.cfg_e_l)).clamp_min(0)
            nvreset=nv-event*reset; nr=(refr-1).clamp_min(0)+event*self.cfg_refractory
            rho=(self.cfg_target_spike_rate*self.chem_scco_rate_scale).clamp(.001,1)
            nri=rip*(399/400)+event/400
            # Native quantile interpolation; detach target voltage as native does.
            q=(1-rho.flatten())*(self.n-1);sorted_v=nv.detach().sort(dim=-1).values
            lo=q.floor().long().view(1,self.z,1).expand(B,-1,-1);hi=(lo+1).clamp_max(self.n-1)
            fract=(q-q.floor()).view(1,self.z,1);tv=sorted_v.gather(-1,lo)*(1-fract)+sorted_v.gather(-1,hi)*fract
            terr=nri-rho;grad=.75*terr+.25*rho*((2+1/rho)*nri-nri.square()/rho-1).clamp(-.2,.2)
            ntb=(tbase+(1-torch.exp(-1/self.cfg_theta_homeostasis_tau_ms.clamp_min(1)))*(tv-offset.detach()-tbase)+.015*grad+self.cfg_theta_homeostasis_gain*terr).clamp(self.cfg_theta-self.cfg_theta_homeostasis_limit,self.cfg_theta+self.cfg_theta_homeostasis_limit)
            nth=ntb+(theta-ntb)*torch.exp(-1/self.cfg_tau_adapt)+self.cfg_beta_adapt*event
            nc=ca*torch.exp(-self.chem_scco_ca_scale/self.cfg_tau_ca)+event
            # Dormant-zone recurrence: freeze membrane state, advance refr/bAP age;
            # exact native cold-state analytical rehydration is not implemented.
            vs,vd,va,theta,tbase,ca,rip,mgate,mbase=[torch.where(active,new,old) for new,old in zip((nvreset,nd,na,nth,ntb,nc,nri,nm,nmb),(vs,vd,va,theta,tbase,ca,rip,mgate,mbase))]
            refr=nr;s=event
            vvip,vip,vsst,vpv=[torch.where(active,new,old) for new,old in zip((new_vvip,new_vip,new_vsst,new_vpv),(vvip,vip,vsst,vpv))]
            branch=torch.where(active4,new_branch,branch);plateau=torch.where(active4,new_plateau,(plateau-1).clamp_min(0));bap=new_bap
            spikes.append(s);gates.append(gate)
            if return_diagnostics:diagnostics.append({'ff_raw':direct_ff,'fb_raw':direct_fb,'rec_raw':direct_rec,'feedback':xs,'soma':nv,'basal':nd,'apical':na})
        result=(torch.stack(spikes,1),torch.stack(gates,1))
        return (*result,diagnostics) if return_diagnostics else result
