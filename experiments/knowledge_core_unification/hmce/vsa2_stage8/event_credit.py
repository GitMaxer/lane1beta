"""Opt-in causal competition and delayed local learning on the actual owner.

No new source winners, spikes or tokens are manufactured. The original Mesh
integrator receives a transient bounded retention scalar and is called once.
Only real final winners can authorize native delayed DendriticTree.learn.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
import torch
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,_project_zonal_events,_zonal_winner_eligibility

@dataclass(frozen=True)
class Policy:
    drop:float=.30
    fixed:float=1.
    def __post_init__(self):
        if not math.isfinite(self.drop) or not 0<=self.drop<=.35 or not 1-self.drop<=self.fixed<=1:raise ValueError('bounded recurrence policy')

@torch.no_grad()
def innovation(spikes,weights,prior,mesh):
    p=_project_zonal_events(spikes.float(),mesh.zone_targets,mesh.zone_connection_weights,mesh.connections_per_source)
    p=(p*weights.clamp_min(0).reshape(-1,1,1)).amax(0)
    if not bool(p.any()) or not bool(prior.any()):return 0.,False
    a=p.flatten();b=prior.flatten()
    novelty=1-float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-12))
    return max(0.,min(1.,novelty)),True

@torch.no_grad()
def eligibility(mesh,spikes,final):
    """Current same-tick sparse transpose; never the decayed past trace."""
    if spikes.ndim!=3 or spikes.shape[1]!=1 or final.shape!=(1,spikes.shape[-1]):raise ValueError('single actual physical exposure')
    edge=_zonal_winner_eligibility(spikes,final,mesh.zone_targets,mesh.zone_connection_weights)
    mass=edge.sum(-1)
    if bool((mass[spikes[:,0]<=0]!=0).any()):raise RuntimeError('silent source received credit')
    return mass

@contextmanager
def scope(core,mode,policy=Policy(),*,capture_credit=False):
    """Scoped class hooks for one disposable owner; not concurrent production API."""
    if mode not in ('stock','adaptive','fixed'):raise ValueError('mode')
    if any((core.learning_enabled,core.life.learning_enabled,core.online_learning_enabled,core.dialogue_writes_enabled)):raise RuntimeError('use explicit isolated delayed credit only')
    dendrites=tuple(c.dendrite for c in core.moe_cortex.columns);ids={id(d):i for i,d in enumerate(dendrites)};mesh=core.moe_cortex.synaptic_mesh
    d0=DendriticTree.step;m0=CorticalSynapticMesh.integrate
    if getattr(d0,'_hmce8',False) or getattr(m0,'_hmce8',False):raise RuntimeError('nested experimental scope')
    dend=[];events=[];offset=0
    def dstep(d,x_in,*args,**kwargs):
        g=d0(d,x_in,*args,**kwargs)
        if id(d) in ids:
            clone=lambda x:x.detach().clone()
            dend.append(dict(zone=ids[id(d)],x=clone(x_in),branch=clone(d._last_branch_act),plateau=clone(d._last_on),prediction=clone(d.somatic_prediction())))
        return g
    def mstep(m,spikes_by_zone,zone_weights,chemistry,tick_id,*args,**kwargs):
        nonlocal offset
        if m is not mesh:return m0(m,spikes_by_zone,zone_weights,chemistry,tick_id,*args,**kwargs)
        before=m.population_state.detach().clone()
        nov,eligible=innovation(spikes_by_zone,zone_weights,before,m)
        factor=1. if not eligible or mode=='stock' else 1-policy.drop*nov if mode=='adaptive' else policy.fixed
        if chemistry is None or chemistry.phase!='awake':factor=1.
        original=m.base_retention
        try:
            m.base_retention=original*factor
            if capture_credit:
                if args:raise RuntimeError('explicit native capture keyword required')
                kwargs['capture_eligibility']=True
            out=m0(m,spikes_by_zone,zone_weights,chemistry,tick_id,*args,**kwargs)
        finally:m.base_retention=original
        own=dend[offset:];offset=len(dend)
        if len({r['zone'] for r in own})!=len(own):raise RuntimeError('ambiguous dendritic exposure clock')
        mass=eligibility(m,spikes_by_zone.detach().float(),out.final_source)
        actual=out.final_source.detach().clone();raw=out.winner_zone.detach().clone();spikes=spikes_by_zone.detach().clone()
        states=chemistry.zone_state.detach().clone() if chemistry is not None else None
        ch=dict(chemistry.global_state) if chemistry is not None else {}
        events.append(dict(tick=tick_id,mode=mode,novelty=nov,eligible=eligible,factor=factor,retention=out.recurrent_retention,
            dend=own,spikes=spikes,final=actual,raw=raw,mass=mass.detach().clone(),mesh=out.activity.detach().clone(),
            prior=before,zone_weights=zone_weights.detach().clone(),zone_state=states,chemical=ch,
            awake=chemistry is not None and chemistry.phase=='awake'))
        return out
    dstep._hmce8=mstep._hmce8=True
    try:
        DendriticTree.step=dstep;CorticalSynapticMesh.integrate=mstep
        yield events
    finally:DendriticTree.step=d0;CorticalSynapticMesh.integrate=m0

@torch.no_grad()
def local_error(row,zone,*,sham=False):
    sp=row['spikes'][zone,0].float();mass=row['mass'][zone].float()
    d=next((x for x in row['dend'] if x['zone']==zone),None)
    if d is None or not row['awake'] or row['zone_state'] is None or not bool(mass.any()):return None
    if not bool((mass[sp<=0]==0).all()):raise RuntimeError('credit cannot follow a silent sender')
    prediction=d['prediction'].reshape(-1).float()
    if prediction.shape!=sp.shape:raise RuntimeError('local soma geometry')
    # Native sigmoid prediction residual, scaled by the actual mass of
    # current winning sparse edges. No semantic label/target token enters.
    e=(sp.clamp(0,1)-prediction)*mass.clamp(0,1)
    if sham:
        ix=torch.nonzero(sp>0,as_tuple=False).reshape(-1)
        if len(ix)>1:
            e=e.clone();e[ix]=e[ix].roll(1)
    atp,ado,_=row['zone_state'][zone].tolist();da=float(row['chemical'].get('da_phasic',0.))
    gate=max(0.,min(1.,atp))*1/(1+(max(0.,ado)/.35)**2)*max(.25,min(1.5,1+da))
    if not math.isfinite(gate) or gate<=0 or not bool(e.any()):return None
    return d,e.unsqueeze(0),gate

@torch.no_grad()
def commit(core,events,*,sham=False,eta=.025):
    """Consume exact exposures once, use the native delayed learning API.

    This is explicit local experimental training, not an online lifecycle
    activation. No externally invented branch activity is accepted.
    """
    ticks=[r['tick'] for r in events]
    if ticks!=sorted(set(ticks)) or any(r.get('consumed') for r in events):raise ValueError('stale or duplicate event credit')
    if not 0<eta<=.025:raise ValueError('bounded eta')
    prepared=[]
    for r in events:
        for z in range(len(core.moe_cortex.columns)):
            a=local_error(r,z,sham=sham)
            if a is not None:prepared.append((z,*a))
    # All receipts consumed before learning, including no-event exposures.
    for r in events:r['consumed']=True
    result=[]
    for z,d,e,gate in prepared:
        tree=core.moe_cortex.columns[z].dendrite
        value=tree.learn(error=e.to(tree.alpha),x_in=d['x'].to(tree.w_syn),f_mod=gate,eta=eta,
            branch_evidence=(d['branch'].to(tree.alpha),d['plateau'].to(tree.alpha)))
        result.append(dict(zone=z,error_l2=float(e.norm()),gate=gate,native_update=float(value)))
    return result
