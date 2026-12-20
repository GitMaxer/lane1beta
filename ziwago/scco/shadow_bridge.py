"""Integration reference for a fixed BSSC graph; not a Ziwago mesh replacement.
Host supplies time and chemistry. No decoder, no host mutation, no learning.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib,pickle
import numpy as np
from .core import Compiler
from .chemistry import Actuation

@dataclass(frozen=True)
class ShadowFrame:
    tick_id: int
    activity: np.ndarray # [batch,population], binary
    input_rate: np.ndarray # [batch,zones], diagnostics only
    output_rate: np.ndarray # [batch,zones], diagnostics only

class ShadowMesh:
    def __init__(self,cfg,edges,*,stream_ids,pairs=(),recurrent=(),population_zones=None,start_tick=0):
        ids=tuple(stream_ids)
        if not ids or len(set(ids))!=len(ids) or not isinstance(start_tick,int) or start_tick<0:
            raise ValueError('stable unique stream IDs and nonnegative host tick required')
        edges,pairs,recurrent=tuple(edges),tuple(pairs),tuple(recurrent)
        self.cfg=cfg;self.stream_ids=ids;self.start_tick=start_tick;self.next_tick=start_tick
        self._streams=[Compiler(cfg,edges,pairs,recurrent,population_zones) for _ in ids]
        self._graph_id=hashlib.sha256(pickle.dumps((cfg,edges,pairs,recurrent,tuple(self._streams[0].population_zones.tolist()),ids,start_tick))).hexdigest()

    def snapshot(self):
        return dict(version=1,graph=self._graph_id,next_tick=self.next_tick,states=[s.snapshot() for s in self._streams])

    def restore(self,state):
        if state['version']!=1 or state['graph']!=self._graph_id or len(state['states'])!=len(self._streams):raise ValueError('incompatible shadow snapshot')
        tick=state['next_tick'];local=tick-self.start_tick
        if not isinstance(tick,int) or local<0:raise ValueError('snapshot clock')
        for s,src in zip(self._streams,state['states']):
            dst=s.snapshot()
            if set(src)!=set(dst) or src['tick']!=local:raise ValueError('snapshot state clock')
            for k,v in dst.items():
                if k=='tick':continue
                if not isinstance(src[k],np.ndarray) or src[k].shape!=v.shape or src[k].dtype!=v.dtype or not np.all(np.isfinite(src[k])):raise ValueError('snapshot array')
            if not np.all((src['last']==0)|(src['last']==1)) or not np.all((src['history']==0)|(src['history']==1)) or np.any(src['refractory']<0):raise ValueError('snapshot binary or refractory')
        for s,src in zip(self._streams,state['states']):s.restore(src)
        self.next_tick=tick

    @contextmanager
    def imagined(self):
        state=self.snapshot()
        try:yield self
        finally:self.restore(state)

    def step(self,spikes_by_zone,act,*,stream_ids):
        if tuple(stream_ids)!=self.stream_ids:raise ValueError('stream identity/order mismatch')
        if act.tick!=self.next_tick:raise ValueError('host clock discontinuity')
        c=self.cfg;x=np.asarray(spikes_by_zone)
        if x.shape!=(c.zones,len(self.stream_ids),c.sources_per_zone) or not np.all((x==0)|(x==1)):raise ValueError('binary [zone,batch,source] required')
        arrays=[]
        for name in ('release','excitation','inhibition','coincidence','threshold'):
            v=np.array(getattr(act,name),dtype=float,copy=True)
            if v.shape!=(c.zones,) or not np.all(np.isfinite(v)) or np.any(v<0) or (name=='threshold' and np.any(v<=0)) or (name=='release' and np.any(v>1)):raise ValueError('invalid host actuation '+name)
            v.setflags(write=False);arrays.append(v)
        local=Actuation(self.next_tick-self.start_tick,*arrays)
        state=self.snapshot()
        try:
            activity=np.stack([s.step(x[:,i,:],local) for i,s in enumerate(self._streams)])
            inrate=x.mean(axis=2).T.copy();out=np.zeros_like(inrate,dtype=float)
            for z in range(c.zones):
                mask=self._streams[0].population_zones==z
                if mask.any():out[:,z]=activity[:,mask].mean(axis=1)
            for v in (activity,inrate,out):v.setflags(write=False)
            self.next_tick+=1
            return ShadowFrame(act.tick,activity,inrate,out)
        except BaseException:
            self.restore(state);raise

def local_actuation_from_host(snapshot):
    """Explicit first shadow-only mapping of original Ziwago ATP/ADO columns.
    Global release, NE, ACh, zone weights and host load are NOT mapped yet.
    Uses the lab's local inhibition/threshold rules, not old mesh semantics.
    """
    z=snapshot.zone_state
    if hasattr(z,'detach'):z=z.detach().cpu().numpy()
    z=np.asarray(z,dtype=float)
    if z.ndim!=2 or z.shape[1]!=3 or not np.all(np.isfinite(z)) or np.any((z[:,0]<0)|(z[:,0]>1)) or np.any(z[:,1]<0):raise ValueError('invalid host ATP/ADO snapshot')
    atp,ado=z[:,0],z[:,1]
    return Actuation(int(snapshot.tick_id),atp/(1+(ado/.35)**2),np.ones(len(z)),1+ado,np.ones(len(z)),1+.25*ado)
