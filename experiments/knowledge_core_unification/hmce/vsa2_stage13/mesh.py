"""Semantic-aware same-state MESH intervention. Opt-in transient transport.
The reference witness is a retrieved, explicit source field, not a held score.
"""
from contextlib import contextmanager
import copy
import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,_project_zonal_events
from ..vsa2_stage11.credit import row_delta
from ..vsa2_stage12.efficacy import value,permitted,rotate_slots,ready

class TickModel:
    def __init__(self,rows,labels):
        x=np.asarray(rows,float);y=np.eye(3)[np.asarray(labels,int)]
        if x.ndim!=3 or len(x)!=len(y) or set(labels)!={0,1,2}:raise ValueError('balanced observed source states required')
        self.models=[]
        for a in x.transpose(1,0,2):
            mean=a.mean(0);z=a-mean;scale=max(float(np.linalg.norm(z,axis=1).mean()),1e-5);z/=scale
            self.models.append((mean,scale,z.T@np.linalg.solve(z@z.T+.5*np.eye(len(z)),y)))
    def margin(self,activity,index,witness):
        if not 0<=index<len(self.models) or witness not in (0,1,2):raise ValueError('explicit witness and observed tick required')
        a,s,w=self.models[index];v=(np.asarray(activity,float)-a)/s@w
        return float(v[witness]-np.max(np.delete(v,witness)))

def qualified(gain,dist,local,collateral):
    return gain>1e-8 and dist>1e-8 and local>1e-8 and collateral<=2*local+1e-8

@contextmanager
def scope(c,mode,model,witness,switch_tick=3):
    if mode not in ('stock','physical','aligned','slot_sham') or not ready(c):raise ValueError('readonly experimental MESH required')
    if witness not in (0,1,2):raise ValueError('source-grounded witness required')
    owner=c.moe_cortex.synaptic_mesh;original=CorticalSynapticMesh.integrate;rows=[]
    if getattr(original,'_hmce13',False):raise RuntimeError('nested intervention')
    def step(m,spikes,zone_weights,chemistry,tick_id,*args,**kw):
        if m is not owner:return original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        w=m.recurrent_connection_weights.detach().clone();before=m.population_state.detach().clone()[0]
        apply=mode!='stock' and len(rows)>=switch_tick
        cf=original(copy.deepcopy(m) if apply else m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        p=_project_zonal_events(spikes.float(),m.zone_targets,m.zone_connection_weights,m.connections_per_source)
        za=(p*zone_weights.clamp_min(0).reshape(-1,1,1)*cf.local_chemical_gain.reshape(-1,1,1)*cf.ne_surprise_gain_by_zone.reshape(-1,1,1)*cf.global_release_gain).amax(0)[0]
        rc=torch.zeros_like(before);rc.scatter_add_(0,m.recurrent_targets.reshape(-1),(before[:,None]*w).reshape(-1));rc=cf.recurrent_retention*(.85*before+.15*rc)
        assert torch.allclose(torch.maximum(za,rc).clamp(0,2),cf.activity[0],rtol=1e-4,atol=2e-6)
        margin=(za-rc).abs()/torch.maximum(za,rc).clamp_min(1e-12)
        near=(za>0)&(rc>0)&(margin<=.25)&(chemistry is not None and chemistry.phase=='awake')
        target=near&(cf.final_source[0]==-2);d=torch.zeros_like(w);best=None;attempts=0;probes=[]
        y0=cf.activity[0];b0=model.margin(y0.detach().cpu().numpy(),len(rows),witness)
        if apply and bool(target.any()):
            for sign in (-1,1) if mode!='physical' else (-1,):
                proposal=row_delta(w,m.recurrent_targets,sign*(rc-za).clamp_min(0)*target,before)
                if not bool(proposal.any()):continue
                for amp in (.5,1.):
                    cand=proposal*amp;clone=copy.deepcopy(m);clone.recurrent_connection_weights.copy_(w+cand)
                    alt=original(clone,spikes,zone_weights,chemistry,tick_id,*args,**kw);attempts+=1
                    y=alt.activity[0];dist=float((y-y0).norm());local=float((y-y0).abs()[target].sum());cost=float((y-y0).abs()[~target].sum())
                    phys,_=value(y0,y,za,target);sem=model.margin(y.detach().cpu().numpy(),len(rows),witness)-b0
                    ok=permitted(phys,cost) if mode=='physical' else qualified(sem,dist,local,cost)
                    probes.append(dict(sign=sign,amp=amp,semantic_gain=sem,physical_gain=phys,local=local,collateral=cost,allowed=ok))
                    score=phys-.25*cost if mode=='physical' else sem-.1*cost
                    if ok and (best is None or score>best[0]):best=(score,cand,sem,phys,sign,amp)
            if best is not None:d=best[1] if mode!='slot_sham' else rotate_slots(best[1],w)
        if apply:
            assert torch.equal((w+d)>0,w>0) and float(d.sum(1).abs().max())<1e-6
            try:m.recurrent_connection_weights.copy_(w+d);out=original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
            finally:m.recurrent_connection_weights.copy_(w)
        else:out=cf
        y=out.activity[0];sem=model.margin(y.detach().cpu().numpy(),len(rows),witness)-b0;phys,cost=value(y0,y,za,target)
        if best is not None and mode!='slot_sham':
            assert abs(sem-best[2])<1e-6 and abs(phys-best[3])<1e-6
        rows.append(dict(tick=tick_id,near=int(near.sum()),candidates=int(target.sum()),attempts=attempts,qualified=best is not None,
            sign=None if best is None else best[4],amp=None if best is None else best[5],semantic_gain=sem,physical_gain=phys,collateral=cost,
            l2=float((out.activity-cf.activity).norm()),contacts=int(torch.count_nonzero(d)),dose=float(d.norm()),mass_error=float(d.sum(1).abs().max()),winner_changes=int((out.final_source!=cf.final_source).sum()),probes=probes))
        return out
    step._hmce13=True
    try:CorticalSynapticMesh.integrate=step;yield rows
    finally:CorticalSynapticMesh.integrate=original

def aggregate(rows):
    return {**{k:sum(r[k] for r in rows) for k in ('near','candidates','attempts','qualified','semantic_gain','physical_gain','collateral','l2','contacts','dose','winner_changes')},
            'effective_ticks':sum(r['l2']>1e-8 for r in rows),'max_mass_error':max((r['mass_error'] for r in rows),default=0.),
            'sign_positive':sum(r['sign']==1 for r in rows),'sign_negative':sum(r['sign']==-1 for r in rows)}
