"""Research-only four-tick actual Flat access controller, no native import at module load."""
from dataclasses import dataclass
MODES=('stock','always4','early4')
QUALIFIED=('QUALIFIED','OBSERVED')

def req(v,m):
    if not v:raise RuntimeError(m)
@dataclass(frozen=True,slots=True)
class TickDecision:
    before:int
    cap:int
    state:tuple
class Window:
    def __init__(self,owner,mode,clock):
        req(mode in MODES and type(clock)is int and clock>=0,'exact four-tick policy/clock');self.owner=owner;self.mode=mode;self.clock=clock;self.pending=None;self.events=0;self.ledger=[];self.refused=False
    def next(self,owner,clock,state):
        req(owner is self.owner and type(clock)is int and clock==self.clock and self.pending is None and len(self.ledger)<4,'bound next physical tick')
        req(type(state)is tuple and len(state)==2 and all(type(x)is str for x in state),'typed actual source state')
        if state!=QUALIFIED:self.refused=True
        cap=4 if self.mode!='stock' and not self.refused and (self.mode=='always4'or self.events==0)else 20
        self.pending=TickDecision(clock,cap,state);return self.pending
    def record(self,d,clock,active_spikes,final_zonal):
        req(self.pending is not None and d is self.pending and type(clock)is int and clock==self.clock+1 and type(active_spikes)is int and active_spikes>=0 and type(final_zonal)is int and final_zonal>=0,'exact current native frame receipt')
        self.events+=active_spikes;self.clock=clock;self.ledger.append(dict(before=d.before,tick=clock,cap=d.cap,fact=d.state[0],edge=d.state[1],active_spikes=active_spikes,final_zonal=final_zonal));self.pending=None
    def finish(self):req(len(self.ledger)==4 and self.pending is None,'actual fixed four-tick window');return self.ledger

def count_frame(frame,core,clock):
    # Validate exactly actual source-tagged native frame rather than generic mesh activity.
    import torch
    from ziwago.cortex.moe_cortex import ZoneEventFrame
    req(type(frame)is ZoneEventFrame and type(frame.tick_id)is int and frame.tick_id==clock,'actual exact ZoneEventFrame clock')
    s=frame.spikes_by_zone;w=frame.zone_weights;active=frame.active_zone_ids
    req(isinstance(s,torch.Tensor)and isinstance(w,torch.Tensor)and s.ndim==3 and w.ndim==1 and s.shape[0]==w.numel()==core.moe_cortex.n_columns and bool(torch.isfinite(s).all() and torch.isfinite(w).all() and (s>=0).all()and(w>=0).all()),'actual finite route/spike arrays')
    req(type(active)is tuple and len(active)>0 and len(set(active))==len(active)and all(type(i)is int and 0<=i<len(w)for i in active),'actual active routed zones')
    mask=torch.zeros_like(w,dtype=torch.bool);mask[list(active)]=True
    req(not bool(((w>0)&~mask).any()),'positive route outside native active zone')
    cortical=int(((s>0)&((w>0)&mask).view(-1,1,1)).sum())
    final=core.spiking_language_loop._final_zonal_source_mask(frame)
    req(isinstance(final,torch.Tensor)and final.dtype==torch.bool,'real native final source mask')
    return cortical,int(final.sum()),tuple(active)
