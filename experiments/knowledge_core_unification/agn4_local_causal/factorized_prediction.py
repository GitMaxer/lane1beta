"""Exact-factorized deterministic comparator kernel for multiple proposals.
Precompute native terms independent of g_tree once; retain FP32 addition order.
Batched K candidate predictions are detached math, not biological extra ticks.
"""
from __future__ import annotations
import torch
from physical_prediction import PreTree
from ziwago.core.neuron import mg_block

class Kernel:
    def __init__(self,pre:PreTree):
        self.pre=pre;s=pre.state;c=pre.cfg;m=pre.mods
        self.dt=c['dt'];self.B=s['v_s'];self.D=s['v_d'];self.A=s['v_a'];self.g_l=c['g_l'];self.gd=c['g_d'];self.ga=c['g_a'];self.cm=c['c_m'];self.el=c['e_l'];self.ee=c['e_exc'];self.ec=c['e_cl'];self.ek=c['e_k'];self.tau=c['tau_d'];self.rise=min(pre.rise_cap,self.tau)
        ach=float(m.get('ach',.5));hist=float(m.get('histamine',0.));self.pr=float(m.get('p_rel',1.));gaba=float(m.get('gaba_tonic',1.));ng=float(m.get('nmda_gain',1.));vth=float(m.get('vth_shift',0.))
        self.a1=float(m['a1_gain']) if pre.external else 1.;self.bg=float(m.get('scco_basal_gain',1.));ag=float(m.get('scco_apical_gain',1.));rec=pre.g_rec
        if pre.external:rec=rec*self.a1
        if self.bg!=1.:rec=rec*self.bg
        self.rec_half=rec*.5;self.nmda=pre.g_nmda*ag if ag!=1. else pre.g_nmda
        fb=self.nmda.clamp(min=0.)*(.20+.80*ng*mg_block(self.A,c['mg']));sst=pre.g_sst.clamp(min=0.)*gaba
        Ga=self.g_l+self.ga+fb+sst;Ain=(self.g_l*self.el+self.ga*self.B+fb*self.ee+sst*self.ec)/Ga.clamp(min=1e-6)
        qa=torch.exp(-self.dt/((self.cm*c['tau_d_apical'])/Ga.clamp(min=1e-6)));A=(Ain+(self.A-Ain)*qa).clamp(-100.,40.)
        inh=pre.g_gaba.clamp(min=0.)*gaba*(1.+c['allo_gain']*s['allo']);met=pre.met_gain*(c['k_atp']*(1.-s['energy'])**2+c['k_girk']*s['ado_i'])
        mi=torch.sigmoid((self.B-(-45.))/8.);mgate=s['m_gate']+(mi-s['m_gate'])*min(self.dt/80.,1.);mbase=s['m_baseline']+(mgate-s['m_base'+'line'])*min(self.dt/400.,1.)
        gm=.08*(1./(1.+ach/.5))*(mgate-mbase).clamp(min=0.)
        ah=m.get('ahp_block');ah=None if ah is None or float(ah)<=.65 else float(ah);h1=hist/(hist+.4) if ah is None else ah
        bk=max(1.,max(1.,float(m.get('rate_ceiling',1.))-.30));gahp=.08*s['ca']*(1.-h1)*bk;gpcr=gm+gahp
        ginhtot=inh+met+gpcr;gexctot=self.gd+self.ga;self.Gt=self.g_l+gexctot+ginhtot;self.Gtc=self.Gt.clamp(min=1e-6);self.qs=torch.exp(-self.dt/(self.cm/self.Gtc))
        self.eph=0. if pre.eph is None else pre.eph*self.g_l;self.ext=torch.full_like(pre.g_ampa,1.5);self.zero=torch.zeros_like(self.B)
        self.apical_term=self.ga*A;self.inh_term=inh*self.ec;self.met_term=(met+gpcr)*self.ek
        ap=4.*torch.tanh((A-(-60.)).clamp(min=0.)/15.);self.theta=s['theta']-vth-1.5*ach-ap+c['ado_theta_gain']*s['ado_i']-c['hist_theta_gain']*hist
        self.d_base=self.g_l*self.el+self.gd*self.B
    def evaluate(self,g_tree,*,derivative=False):
        if g_tree.ndim!=2 or g_tree.shape[1]!=self.B.shape[1]:raise ValueError('proposal batch [K, neurons]')
        amp=(self.pre.g_ampa+g_tree).clamp(0.,None)
        if self.pre.external:amp=amp*self.a1
        if self.bg!=1.:amp=amp*self.bg
        basal=amp+self.rec_half;ff=basal.clamp(min=0.)*self.pr;Gd=self.g_l+self.gd+ff;Gc=Gd.clamp(min=1e-6);Din=(self.d_base+ff*self.ee)/Gc
        tau=torch.where(Din>self.D,torch.full_like(Din,self.rise),torch.full_like(Din,self.tau));qd=torch.exp(-self.dt/((self.cm*tau)/Gc));D0=Din+(self.D-Din)*qd;D=D0.clamp(-100.,40.)
        # Exactly original left-to-right addition ordering; constants retained separately.
        Vi=(self.g_l*self.el+self.gd*D+self.apical_term+self.inh_term+self.met_term+self.ext+self.eph+self.zero)/self.Gtc
        V=Vi+(self.B-Vi)*self.qs;m=V-self.theta
        if not derivative:return m,V,basal
        dDin=(self.ee-Din)/Gc;dD=dDin*(1.-qd)+(self.D-Din)*(-self.dt/(self.cm*tau))*qd
        dD=dD*((D0>-100.)&(D0<40.)&(basal>0.)&((self.pre.g_ampa+g_tree)>0.)).float();j=self.gd/self.Gtc*(1.-self.qs)*dD*(self.pr*self.a1*self.bg)
        return m,j
    def counts(self,g_tree):
        m,V,basal=self.evaluate(g_tree);p=self.pre;refr=p.state['refr'];opened=(refr<=0)
        # Metabolic latch config optional for compatibility with AGN4 PreTree.
        if getattr(p,'metabolic_enabled',False):
            wake=(basal.abs()+self.nmda.abs())>=p.wake_cue_threshold;energy=p.state['energy']
            enter=(energy<p.theta_down_atp)|((p.g_gaba>basal+.15)&(~wake)&(V<self.el-1.5));exit_=(energy>=p.theta_up_atp)&wake
            down=(p.prior_down|enter)&(~exit_);opened=opened&(~down)
        return ((m>0)&opened).sum(-1),m
