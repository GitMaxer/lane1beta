"""M322 research-only graded native basal tonic subtraction.
Generalizes existing center_basal_drive from binary 0/1 to beta in [0,1].
Use actual post-step branch voltage/BAC state and native apical potential to
reconstruct exactly the same tonic term. Adjust local branch drive and
native dendritic soma conductance before the real neuron step, not logits,
spikes or Mesh. Experimental context wrapper, no native package change.
"""
from contextlib import contextmanager
import math,torch

def transfer_fraction(tree,apical,theta_ca,beta):
    beta=float(beta)
    if not math.isfinite(beta) or not 0<=beta<=1:raise ValueError('bounded basal centering')
    if beta==0:raise ValueError('zero uses exact original step')
    v=tree.branch_v;th=torch.where(tree.bap_time.unsqueeze(-1)<tree.bac_window,theta_ca-tree.theta_drop,torch.full_like(v,theta_ca))
    if apical is not None:
        a=((apical-(-70.))/30.).clamp(-1.,1.5)
        if a.dim()==1:a=a.unsqueeze(0)
        th=th-a.unsqueeze(-1)*tree.w_apical_gate.to(v.device).unsqueeze(0)*6.
    mg=1./(1.+(1./3.57)*torch.exp(-.062*v));tonic=torch.sigmoid(-th/50.)*(1.+1.5*mg);drive=(tree._last_branch_act-beta*tonic).clamp_min(0.);linear=(tree.alpha.to(v.device).unsqueeze(0)*drive).sum(-1);g=8.*torch.tanh(.18*linear+.025*linear.square()) if tree.enable_deep_7level else linear.clamp(0.,8.);tree._last_branch_act=drive;tree._last_somatic_pred=torch.sigmoid((g-2.)*.8);return g.clamp(0.,8.)

@contextmanager
def fractional_center_context(cls):
    original=cls.step
    def step(self,x_in,soma_spikes,apical_potential=None,dt=1.0,*,plateau_receipt=None):
        beta=float(getattr(self,'orange_center_fraction',0.))
        if not math.isfinite(beta) or not 0<=beta<=1:raise ValueError('bounded basal centering')
        if bool(getattr(self,'center_basal_drive',False)):raise ValueError('fractional experiment requires stock native branch drive')
        if beta==0:return original(self,x_in,soma_spikes,apical_potential=apical_potential,dt=dt,plateau_receipt=plateau_receipt)
        theta=getattr(self,'theta_ca_base',self.theta_ca) if self.branch_v.shape[0]!=(1 if x_in.ndim==1 else x_in.shape[0]) else self.theta_ca
        original(self,x_in,soma_spikes,apical_potential=apical_potential,dt=dt,plateau_receipt=plateau_receipt)
        return transfer_fraction(self,apical_potential,theta,beta)
    cls.step=step
    try:yield
    finally:cls.step=original
