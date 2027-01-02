"""Native pre-tree expected OU distribution, independent of actual future draw.
The deterministic AGN4 comparator is reused as zero-noise reference. Actual
same-tick innovation is available only AFTER physical execution, for audit.
"""
from dataclasses import dataclass
import math
import torch
from physical_prediction import PreTree,FIELDS,CFGS,predict
from receptivity import headroom_weights

@dataclass
class StochasticPre:
    base:PreTree
    old_noise:torch.Tensor
    retention:float
    innovation:float
    gamma:torch.Tensor

def capture_expected(col,l):
    p=col.pyr;c=p.cfg
    if not c.stochastic or l["delivery"] is not None or l["role_vsa_basal_drive"] is not None or c.dt!=1. or p.v_s.shape[0]!=1:
        raise ValueError("unsupported stochastic prediction seam")
    s={n:getattr(p,n).detach().clone() for n in FIELDS}
    cfg={n:float(getattr(c,n)) for n in CFGS};mods=dict(l["mod_ctx"])
    inputs=[l[n].detach().clone() for n in ("g_ampa","g_rec","g_nmda","g_gaba_pv","g_sst_apical")]
    eph=col.lfp.ephaptic_mv.detach().clone() if col.lfp.ephaptic_mv.shape==p.v_s.shape else None
    opened=(p.refr<=0)&~(p.down_phase_mask if getattr(p,"enable_elif_metabolic_gate",False) else torch.zeros_like(p.refr,dtype=torch.bool))
    pre=PreTree(s,cfg,mods,*inputs,eph,float(p.met_gain),float(getattr(p,"basal_rise_cap_ms",20.)),bool(l["external"]),opened.clone(),
                bool(getattr(p,"enable_elif_metabolic_gate",False)),p.down_phase_mask.detach().clone(),
                float(getattr(p,"wake_cue_threshold",0.)),float(getattr(p,"theta_down_atp",0.)),float(getattr(p,"theta_up_atp",0.)))
    # Exact same antecedent somatic conductance as native exact-step. This
    # factor is independent of g_tree and current OU innovation.
    ach=float(l["ach_val"]);hist=float(mods.get("histamine",0.));dt=float(c.dt)
    gaba=float(mods.get("gaba_tonic",1.));inh=pre.g_gaba.clamp(min=0.)*gaba*(1.+c.allo_gain*s["allo"])
    met=pre.met_gain*(c.k_atp*(1.-s["energy"])**2+c.k_girk*s["ado_i"])
    mi=torch.sigmoid((s["v_s"]-(-45.))/8.)
    mg=s["m_gate"]+(mi-s["m_gate"])*min(dt/80.,1.)
    mb=s["m_baseline"]+(mg-s["m_baseline"])*min(dt/400.,1.)
    gm=.08*(1./(1.+ach/.5))*(mg-mb).clamp(min=0.)
    ah=mods.get("ahp_block");h1=hist/(hist+.4) if ah is None or float(ah)<=.65 else float(ah)
    bk=max(1.,max(1.,float(mods.get("rate_ceiling",1.))-.30))
    gpcr=gm+.08*s["ca"]*(1.-h1)*bk
    gt=(c.g_l+(c.g_d+c.g_a)+(inh+met+gpcr)).clamp(min=1e-6)
    qs=torch.exp(-dt/(c.c_m/gt));gamma=(1.-qs)/gt
    retention=math.exp(-dt/c.tau_ou)
    sigma=float(c.sigma)/(1.+1.5*max(0.,float(l["ne_val"])))
    innovation=sigma*math.sqrt(-math.expm1(-2.*dt/c.tau_ou)/2.)
    return StochasticPre(pre,p.noise.detach().clone(),retention,innovation,gamma)

def distribution(pre,g):
    m0,d=predict(pre.base,g)
    mean=m0+pre.gamma*(pre.old_noise*pre.retention)
    sd=pre.gamma.abs()*pre.innovation
    reach=torch.linalg.vector_norm(g-g.mean())*math.sin(.60)*d.abs()
    wt=headroom_weights(mean.detach().cpu().numpy().reshape(-1),
                        sd.detach().cpu().numpy().reshape(-1),
                        reach.detach().cpu().numpy().reshape(-1),
                        pre.base.open_mask.detach().cpu().numpy().reshape(-1))
    return wt,mean,sd,reach

def validate_realized(pre,g,actual_noise,actual_margin):
    # Observation only; never used to select the current candidate.
    m0,_=predict(pre.base,g)
    predicted=m0+pre.gamma*actual_noise
    err=float((predicted-actual_margin).abs().max().item())
    if not math.isfinite(err) or err>2e-4:raise RuntimeError(f"realized comparator ABI error {err}")
    return err
