"""Same-state causal efficacy gate on the actual native MESH integrator.
Experimental only. Counterfactual outputs are never fed into the live cortex.
"""
from contextlib import contextmanager
import copy,weakref,random
import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,_project_zonal_events
from ziwago.organism.trainer_handoff import data_sha256
from ..vsa2_stage11.credit import row_delta

def rotate_slots(d,w):
    out=d.clone()
    for i in range(len(d)):
        ix=torch.where(w[i]>0)[0]
        if len(ix)>1:out[i,ix]=d[i,ix].roll(1)
    return out

def value(base,other,zonal,target):
    # Positive reduction of the actually observed local recurrent excess.
    a=(base-zonal).abs();b=(other-zonal).abs()
    improvement=float((a-b)[target].sum())
    collateral=float((base-other).abs()[~target].sum())
    return improvement,collateral

def permitted(improvement,collateral):
    return improvement>1e-8 and collateral<=2*improvement+1e-8

def owner_pin(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
def raw_rows(rows):
    return [{k:(vars(v) if k=='sample' and v is not None else v) for k,v in x.items()} for x in rows]
def ready(c):
    return not any((c.learning_enabled,c.life.learning_enabled,c.online_learning_enabled,c.dialogue_writes_enabled)) and not getattr(c,'_evaluation_depth',0)

_SEALS={}
class Receipt:
    def __init__(self):self.rows=[]
    def commit(self,c,*,sham=False):
        issued=_SEALS.pop(id(self),None)
        if issued is None or issued[0]() is not self or issued[1] is not c or not ready(c) or type(sham) is not bool:raise ValueError('only exact unconsumed owner capture')
        if (owner_pin(c),data_sha256(raw_rows(self.rows)))!=issued[2:]:raise ValueError('stale or modified causal receipt')
        # New Stage12 owner-sealed path: call the original native MESH learner,
        # not Stage10's separate lease API (and never fabricate its receipt).
        if any(r.get('consumed') for r in self.rows):raise ValueError('duplicate credit')
        eligible=[r for r in self.rows if r['eligible'] and bool(r['eligibility'].any()) and bool(r['credit'].any())]
        for r in self.rows:r['consumed']=True
        if not eligible:return dict(updates=0,delta=0.,receipts=0,rotated_credit_cells=0)
        old=c.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
        m=c.moe_cortex.synaptic_mesh;w=m.recurrent_connection_weights.detach().clone();z=m.zone_connection_weights.detach().clone()
        cs=[];rotated=0
        for r in eligible:
            a=r['credit'].clone()
            if sham:
                ix=torch.where(r['final']==-2)[0]
                if len(ix)>1:a[ix]=a[ix].roll(1)
            rotated+=int(torch.count_nonzero(a-r['credit']));cs.append(a)
        try:
            g=m.learn(torch.stack(cs),eligibility_by_tick=[torch.zeros_like(z) for r in eligible],
                recurrent_eligibility_by_tick=[r['eligibility'] for r in eligible],
                plasticity_by_tick=[r['sample'] for r in eligible],temporal_credit_denominator=len(eligible),task_modulation=1.)
            if not torch.equal(z,m.zone_connection_weights) or not torch.equal(w>0,m.recurrent_connection_weights>0):raise RuntimeError('protected native contact support changed')
            return dict(updates=int(g>0),delta=float((m.recurrent_connection_weights-w).norm()),receipts=len(eligible),rotated_credit_cells=rotated)
        except BaseException:
            c.load_runtime_state(old,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
            assert owner_pin(c)==issued[2]
            raise

@contextmanager
def scope(c,mode='stock',*,authorize=False):
    if mode not in ('stock','efficacy','slot_sham') or not ready(c):raise ValueError('disposable readonly owner and valid policy required')
    if type(authorize) is not bool:raise ValueError('explicit capture permission')
    if authorize:
        from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
        if mode=='stock' or type(c) is not Flat:raise ValueError('actual causal native owner required')
        for key,seal in tuple(_SEALS.items()):
            if seal[1] is c:_SEALS.pop(key,None)
    owner=c.moe_cortex.synaptic_mesh;original=CorticalSynapticMesh.integrate;receipt=Receipt()
    if getattr(original,'_hmce12',False):raise RuntimeError('nested causal transport')
    def step(m,spikes,zone_weights,chemistry,tick_id,*args,**kw):
        if m is not owner:return original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        w=m.recurrent_connection_weights.detach().clone();before=m.population_state.detach().clone()[0]
        if mode=='stock':cf=original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        else:cf=original(copy.deepcopy(m),spikes,zone_weights,chemistry,tick_id,*args,**kw)
        p=_project_zonal_events(spikes.float(),m.zone_targets,m.zone_connection_weights,m.connections_per_source)
        za=(p*zone_weights.clamp_min(0).reshape(-1,1,1)*cf.local_chemical_gain.reshape(-1,1,1)*cf.ne_surprise_gain_by_zone.reshape(-1,1,1)*cf.global_release_gain).amax(0)[0]
        rc=torch.zeros_like(before);rc.scatter_add_(0,m.recurrent_targets.reshape(-1),(before[:,None]*w).reshape(-1));rc=cf.recurrent_retention*(.85*before+.15*rc)
        assert torch.allclose(torch.maximum(za,rc).clamp(0,2),cf.activity[0],rtol=1e-4,atol=2e-6)
        margin=(za-rc).abs()/torch.maximum(za,rc).clamp_min(1e-12);awake=chemistry is not None and chemistry.phase=='awake'
        near=(za>0)&(rc>0)&(margin<=.25)&awake
        target=near&(cf.final_source[0]==-2);d=torch.zeros_like(w);best=None;attempts=0
        if mode!='stock' and bool(target.any()):
            # A local direction that counteracts the redundant recurrent excess;
            # conserve row mass and support, then qualify actual physical efficacy.
            proposal=row_delta(w,m.recurrent_targets,-(rc-za).clamp_min(0)*target,before)
            for scale in (.5,1.):
                cand=proposal*scale
                if not bool(cand.any()):continue
                probe=copy.deepcopy(m);probe.recurrent_connection_weights.copy_(w+cand)
                alt=original(probe,spikes,zone_weights,chemistry,tick_id,*args,**kw);attempts+=1
                gain,cost=value(cf.activity[0],alt.activity[0],za,target)
                if permitted(gain,cost):
                    score=gain-.25*cost
                    if best is None or score>best[0]:best=(score,cand,gain,cost)
            if best is not None:d=best[1] if mode=='efficacy' else rotate_slots(best[1],w)
        if mode=='stock':out=cf
        else:
            assert torch.equal((w+d)>0,w>0) and float(d.sum(1).abs().max())<1e-6
            try:m.recurrent_connection_weights.copy_(w+d);out=original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
            finally:m.recurrent_connection_weights.copy_(w)
        now=out.activity[0].detach().clone();final=out.final_source[0].detach().clone()
        gain,cost=value(cf.activity[0],now,za,target)
        if mode=='efficacy' and best is not None:
            assert permitted(gain,cost) and abs(gain-best[2])<1e-6 and abs(cost-best[3])<1e-6
        # Exact effective proposal, actual final recurrent receiver, actual
        # preactivity, chemistry and observed local residual must all coincide.
        qualified=best is not None
        mask=target&(final==-2) if qualified else torch.zeros_like(target)
        eligible=(before.clamp(0,1)[:,None]*now[m.recurrent_targets]*mask[m.recurrent_targets])*(w+d)
        credit=(za-now)*mask
        receipt.rows.append(dict(tick=tick_id,eligible=qualified,near=near,target=target,attempts=attempts,credit=credit,eligibility=eligible,final=final,sample=chemistry.plasticity_at(tick_id) if awake else None,dose=float(d.norm()),mass_error=float(d.sum(1).abs().max()),contacts=int(torch.count_nonzero(d)),source_change=int((out.final_source!=cf.final_source).sum()),l2=float((out.activity-cf.activity).norm()),gain=gain,cost=cost))
        return out
    step._hmce12=True
    try:CorticalSynapticMesh.integrate=step;yield receipt
    finally:CorticalSynapticMesh.integrate=original
    if authorize:
        ticks=[x['tick'] for x in receipt.rows]
        if not ticks or ticks!=list(range(ticks[0],ticks[-1]+1)) or ticks[-1]!=c.chemistry.tick or ticks[-1]!=c.moe_cortex.global_clock_tick or not ready(c):raise ValueError('incomplete owner-native capture')
        key=id(receipt);ref=weakref.ref(receipt,lambda _: _SEALS.pop(key,None))
        _SEALS[key]=(ref,c,owner_pin(c),data_sha256(raw_rows(receipt.rows)))

def summarize(rows):
    return dict(near_ticks=sum(bool(x['near'].any()) for x in rows),near_cells=sum(int(x['near'].sum()) for x in rows),recurrent_candidates=sum(int(x['target'].sum()) for x in rows),attempts=sum(x['attempts'] for x in rows),qualified_ticks=sum(x['eligible'] for x in rows),effective_ticks=sum(x['l2']>1e-8 for x in rows),dose=sum(x['dose'] for x in rows),contacts=sum(x['contacts'] for x in rows),winner_changes=sum(x['source_change'] for x in rows),cf_l2=sum(x['l2'] for x in rows),gain=sum(x['gain'] for x in rows),collateral=sum(x['cost'] for x in rows),max_mass_error=max((x['mass_error'] for x in rows),default=0.),eligible_contacts=sum(int(torch.count_nonzero(x['eligibility'])) for x in rows))
