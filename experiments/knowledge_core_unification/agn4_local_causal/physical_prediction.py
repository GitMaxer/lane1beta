"""Read-only one-tick physical predictor for the current deterministic native ABI.
Consumes already available pre-tree state and conductances; no second neuron step,
no RNN/decoder target, no future event. Formula domain deliberately excludes
stochastic OU soma noise and nonstandard afferent delivery/role injection.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch
from ziwago.core.neuron import mg_block

FIELDS=('v_s','v_d','v_a','theta','refr','ca','energy','ado_i','allo','m_gate','m_baseline','r_ip','theta_base')
CFGS=('g_l','g_d','g_a','e_l','e_exc','e_cl','e_k','c_m','tau_d','tau_d_apical','dt','mg','k_atp','k_girk','allo_gain','ado_theta_gain','hist_theta_gain')

@dataclass
class PreTree:
    state:dict
    cfg:dict
    mods:dict
    g_ampa:torch.Tensor
    g_rec:torch.Tensor
    g_nmda:torch.Tensor
    g_gaba:torch.Tensor
    g_sst:torch.Tensor
    eph:torch.Tensor|None
    met_gain:float
    rise_cap:float
    external:bool
    open_mask:torch.Tensor
    metabolic_enabled:bool=False
    prior_down:torch.Tensor|None=None
    wake_cue_threshold:float=0.
    theta_down_atp:float=0.
    theta_up_atp:float=0.

def capture(col,locals_):
    p=col.pyr;c=p.cfg
    if bool(c.stochastic) or locals_['delivery'] is not None or locals_['role_vsa_basal_drive'] is not None:raise ValueError('unsupported physical predictor path')
    if c.dt!=1. or p.v_s.shape[0]!=1:raise ValueError('only one-tick batch-one physical ABI')
    state={n:getattr(p,n).detach().clone() for n in FIELDS};cfg={n:float(getattr(c,n)) for n in CFGS};mods=dict(locals_['mod_ctx']);
    names=('g_ampa','g_rec','g_nmda','g_gaba_pv','g_sst_apical');inputs=[locals_[n].detach().clone() for n in names]
    eph=col.lfp.ephaptic_mv.detach().clone() if col.lfp.ephaptic_mv.shape==p.v_s.shape else None
    open_mask=(p.refr<=0)&~(p.down_phase_mask if getattr(p,'enable_elif_metabolic_gate',False) else torch.zeros_like(p.refr,dtype=torch.bool))
    return PreTree(state,cfg,mods,*inputs,eph,float(p.met_gain),float(getattr(p,'basal_rise_cap_ms',20.)),bool(locals_['external']),open_mask.detach().clone(),bool(getattr(p,'enable_elif_metabolic_gate',False)),p.down_phase_mask.detach().clone(),float(getattr(p,'wake_cue_threshold',0.)),float(getattr(p,'theta_down_atp',0.)),float(getattr(p,'theta_up_atp',0.)))

def predict(pre:PreTree,g_tree):
    """FP32 native deterministic comparator and local derivative wrt g_tree.
    No state writes, clamp derivatives are local one-sided, branch switch not
    differentiable at equality. Current conductance proposal already computed.
    """
    s=pre.state;c=pre.cfg;m=pre.mods
    dt=c['dt'];B=s['v_s'];old_d=s['v_d'];old_a=s['v_a'];g_l=c['g_l'];gd=c['g_d'];ga=c['g_a'];cm=c['c_m'];el=c['e_l'];ee=c['e_exc'];ec=c['e_cl'];ek=c['e_k']
    ach=float(m.get('ach',.5));hist=float(m.get('histamine',0.));pr=float(m.get('p_rel',1.));gaba=float(m.get('gaba_tonic',1.));ng=float(m.get('nmda_gain',1.));vth=float(m.get('vth_shift',0.))
    a1=float(m['a1_gain']) if pre.external else 1.;bg=float(m.get('scco_basal_gain',1.));ag=float(m.get('scco_apical_gain',1.));
    # Match column order, including FP32 rounding when separate gains are used.
    amp=(pre.g_ampa+g_tree).clamp(0.,None);rec=pre.g_rec
    if pre.external:amp=amp*a1;rec=rec*a1
    if bg!=1.:amp=amp*bg;rec=rec*bg
    nmda=pre.g_nmda*ag if ag!=1. else pre.g_nmda
    basal=amp+rec*.5
    ff=basal.clamp(min=0.)*pr
    Gd=g_l+gd+ff;Din=(g_l*el+gd*B+ff*ee)/Gd.clamp(min=1e-6)
    tau=torch.where(Din>old_d,torch.full_like(old_d,min(pre.rise_cap,c['tau_d'])),torch.full_like(old_d,c['tau_d']))
    qd=torch.exp(-dt/((cm*tau)/Gd.clamp(min=1e-6))); D0=Din+(old_d-Din)*qd;D=D0.clamp(-100.,40.)
    fb=nmda.clamp(min=0.)*(.20+.80*ng*mg_block(old_a,c['mg']));sst=pre.g_sst.clamp(min=0.)*gaba
    Ga=g_l+ga+fb+sst;Ain=(g_l*el+ga*B+fb*ee+sst*ec)/Ga.clamp(min=1e-6)
    qa=torch.exp(-dt/((cm*c['tau_d_apical'])/Ga.clamp(min=1e-6)));A=(Ain+(old_a-Ain)*qa).clamp(-100.,40.)
    inh=pre.g_gaba.clamp(min=0.)*gaba*(1.+c['allo_gain']*s['allo'])
    met=pre.met_gain*(c['k_atp']*(1.-s['energy'])**2+c['k_girk']*s['ado_i'])
    mi=torch.sigmoid((B-(-45.))/8.);mgate=s['m_gate']+(mi-s['m_gate'])*min(dt/80.,1.);mbase=s['m_baseline']+(mgate-s['m_baseline'])*min(dt/400.,1.)
    gm=.08*(1./(1.+ach/.5))*(mgate-mbase).clamp(min=0.)
    ah=m.get('ahp_block');ah=None if ah is None or float(ah)<=.65 else float(ah)
    h1=hist/(hist+.4) if ah is None else ah
    bk=max(1.,max(1.,float(m.get('rate_ceiling',1.))-.30));gahp=.08*s['ca']*(1.-h1)*bk;gpcr=gm+gahp
    ginhtot=inh+met+gpcr;gexctot=gd+ga;Gt=g_l+gexctot+ginhtot
    eph=0. if pre.eph is None else pre.eph*g_l;ext=torch.full_like(basal,1.5)
    Vi=(g_l*el+gd*D+ga*A+inh*ec+(met+gpcr)*ek+ext+eph+torch.zeros_like(B))/Gt.clamp(min=1e-6)
    qs=torch.exp(-dt/(cm/Gt.clamp(min=1e-6)));V=Vi+(B-Vi)*qs
    ap=4.*torch.tanh((A-(-60.)).clamp(min=0.)/15.);theta=s['theta']-vth-1.5*ach-ap+c['ado_theta_gain']*s['ado_i']-c['hist_theta_gain']*hist
    margin=V-theta
    dDin=(ee-Din)/Gd.clamp(min=1e-6);dD=dDin*(1.-qd)+(old_d-Din)*(-dt/(cm*tau))*qd
    dD=dD*((D0>-100.)&(D0<40.)&(basal>0.)&((pre.g_ampa+g_tree)>0.)).float();derivative=gd/Gt.clamp(min=1e-6)*(1.-qs)*dD*(pr*a1*bg)
    return margin,derivative

def susceptibility(pre,g_tree,*,floor=.10,angle=.35):
    m,g=predict(pre,g_tree);a=g_tree.detach().float();rho=torch.linalg.vector_norm(a-a.mean());reach=(rho*math.sin(angle)*g.abs()).clamp(min=.025)
    # Symmetric estimated distance to natural threshold; no target spike and no
    # change of comparator. Weight is bounded and source-independent.
    q=torch.exp(-.5*(m.abs()/reach)**2)*pre.open_mask.float()
    return (floor+(1.-floor)*q).detach().cpu().numpy().reshape(-1),m.detach().cpu().numpy(),g.detach().cpu().numpy()
