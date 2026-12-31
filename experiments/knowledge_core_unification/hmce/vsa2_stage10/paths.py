"""Path-local transient transport and event-qualified native plasticity.

No structural insertion, no forced spikes, no new knowledge identity.
Training uses actual within-tick recurrent eligibility and measured chemistry.
"""
from contextlib import contextmanager
import copy
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

def normalized(x):
    return x / x.abs().sum().clamp_min(1e-12)

def delta_for(weights,targets,trace,age,*,sham=False):
    """Row-balanced redistribution on existing contacts; equal-dose slot sham."""
    support=weights>0
    signal=trace[targets]*trace.abs()[:,None]
    signal=signal.clamp(-1,1)*support
    signal=(signal-(signal.sum(1,keepdim=True)/support.sum(1,keepdim=True).clamp_min(1))*support)
    # Normalize per-row maximum only when nonzero, preserve relative strength.
    mx=signal.abs().amax(1,keepdim=True)
    # Bound to <=20% of smallest active contact; rotation preserves support and dose.
    minimum=torch.where(support,weights,torch.inf).amin(1,keepdim=True)
    minimum=torch.where(torch.isfinite(minimum),minimum,0.)
    strength=(trace.abs()[:,None]).clamp(0,1)
    d=.20*(.65**age)*minimum*strength*signal/mx.clamp_min(1e-12)
    if sham:
        d=d.clone()
        for i in range(len(d)):
            ix=torch.where(support[i])[0]
            if len(ix)>1:d[i,ix]=d[i,ix].roll(1)
    assert bool(((weights+d)>=0).all()) and float(d.sum(1).abs().max())<1e-6
    return d

@contextmanager
def paths(core,mode='local'):
    """Temporary per-edge change during subsequent silent native ticks only."""
    if mode not in ('local','sham','stock'):raise ValueError('mode')
    if any((core.learning_enabled,core.life.learning_enabled,core.online_learning_enabled,core.dialogue_writes_enabled)):raise RuntimeError('read-only disposable trial')
    owner=core.moe_cortex.synaptic_mesh;original=CorticalSynapticMesh.integrate
    trace=None;goal=None;source_tick=None;age=0;last=None;rows=[]
    def step(m,spikes,zone_weights,chemistry,tick_id,*args,**kw):
        nonlocal trace,goal,source_tick,age,last
        if m is not owner:return original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        if last is not None and tick_id!=last+1:raise ValueError('nonconsecutive receipt')
        last=tick_id;prior=m.population_state.detach().clone()[0];awake=chemistry is not None and chemistry.phase=='awake';incoming=bool(spikes.any())
        if not awake or incoming or not bool(prior.any()) or age>=2:trace=goal=source_tick=None;age=0
        base=m.recurrent_connection_weights.detach().clone();d=torch.zeros_like(base)
        eligible=trace is not None
        if eligible and mode!='stock':d=delta_for(base,m.recurrent_targets,trace,age,sham=mode=='sham')
        # Same-state stock counterfactual, with exact same native presynaptic input.
        cf=None
        if bool(d.any()):
            clone=copy.deepcopy(m)
            cf=original(clone,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        try:
            m.recurrent_connection_weights.copy_(base+d)
            out=original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        finally:m.recurrent_connection_weights.copy_(base)
        current=out.activity.detach().clone()[0];winner=out.final_source.detach().clone()[0]
        # Actual connected pre-post receipt, not the decayed recurrent eligibility matrix.
        rec=(prior.clamp(0,1)[:,None]*current[m.recurrent_targets]*(winner[m.recurrent_targets]==-2))*(base+d)
        credit=torch.zeros_like(current);sample=None
        if eligible:
            # Compare actual subsequent recurrence with the real earlier event.
            credit=(goal-current/current.abs().max().clamp_min(1e-12)).clamp(-1,1)
            credit=credit*(winner==-2)
            sample=chemistry.plasticity_at(tick_id);age+=1
        rows.append(dict(tick=tick_id,source_tick=source_tick,eligible=eligible,awake=awake,incoming=incoming,age=age,
            activity=current,final=winner,prior=prior,eligibility=rec,credit=credit,sample=sample,
            dose=float(d.norm()),mass_error=float(d.sum(1).abs().max()),changed_contacts=int(torch.count_nonzero(d)),
            counterfactual_l2=0. if cf is None else float((out.activity-cf.activity).norm()),
            counterfactual_sources=0 if cf is None else int((out.final_source!=cf.final_source).sum())))
        if incoming and awake and bool((winner>=0).any()) and bool(prior.any()):
            goal=current*(winner>=0);goal=goal/goal.abs().max().clamp_min(1e-12)
            prior_norm=prior/prior.abs().max().clamp_min(1e-12)
            trace=(goal-prior_norm).clamp(-1,1);source_tick=tick_id;age=0
            if not bool(trace.any()):trace=goal=source_tick=None
        return out
    try:CorticalSynapticMesh.integrate=step;yield rows
    finally:CorticalSynapticMesh.integrate=original

@torch.no_grad()
def learn(core,rows,*,sham=False):
    """Actual native time-resolved recurrent-only learning on observed receipts."""
    if any(r.get('consumed') for r in rows):raise ValueError('duplicate credit')
    for r in rows:r['consumed']=True
    m=core.moe_cortex.synaptic_mesh
    eligible=[r for r in rows if r['eligible'] and bool(r['eligibility'].any()) and bool(r['credit'].any())]
    if not eligible:return dict(updates=0,delta=0.,receipts=0)
    cs=[]
    for r in eligible:
        a=r['credit'].clone()
        if sham:
            ix=torch.where(r['final']==-2)[0]
            if len(ix)>1:a[ix]=a[ix].roll(1)
        cs.append(a)
    before=m.recurrent_connection_weights.clone();z=m.zone_connection_weights.clone()
    gain=m.learn(torch.stack(cs),eligibility_by_tick=[torch.zeros_like(z) for r in eligible],
       recurrent_eligibility_by_tick=[r['eligibility'] for r in eligible],plasticity_by_tick=[r['sample'] for r in eligible],
       temporal_credit_denominator=len(eligible),task_modulation=1.)
    assert torch.equal(z,m.zone_connection_weights) and torch.equal(before>0,m.recurrent_connection_weights>0)
    return dict(updates=int(gain>0),delta=float((m.recurrent_connection_weights-before).norm()),receipts=len(eligible))
