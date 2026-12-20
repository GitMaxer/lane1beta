"""Deterministically replay a complete-prefix exported diagnostic trace.
The original host is neither instantiated nor mutated. This is not a host replay.
"""
import json
from types import SimpleNamespace
import numpy as np
from .core import Config, Edge, Coincidence
from .shadow_bridge import ShadowMesh, local_actuation_from_host
from .adaptive_runtime import AdaptiveMesh, AdaptiveConfig

def replay_trace(path):
    with np.load(path,allow_pickle=False) as data:
        m=json.loads(str(data['metadata'].item()))
        if m['schema'] not in (1,2) or m['chemistry_mapping']!='lab_atp_ado_v1' or not m['complete_prefix']:
            raise ValueError('unsupported or truncated trace: complete initial history required')
        ticks=data['ticks'];n=len(ticks)
        if n<1 or not np.array_equal(ticks,np.arange(m['start_tick'],m['start_tick']+n)):
            raise ValueError('noncontiguous trace')
        if any(len(data[k])!=n for k in ('spikes','host','shadow','zone_state','zone_weights')) or len(m['chemicals'])!=n:
            raise ValueError('invalid trace length')
        cls=AdaptiveMesh if m['schema']==2 else ShadowMesh
        kwargs={'adaptive':AdaptiveConfig(**m['adaptive'])} if m['schema']==2 else {}
        shadow=cls(Config(**m['config']),[Edge(**x) for x in m['edges']],**kwargs,
                          stream_ids=('organism',),pairs=[Coincidence(**x) for x in m['pairs']],
                          recurrent=[Edge(**x) for x in m['recurrent']],
                          population_zones=m['population_zones'],start_tick=m['start_tick'])
        match=0
        for i,t in enumerate(ticks):
            snapshot=SimpleNamespace(tick_id=int(t),zone_state=data['zone_state'][i])
            out=shadow.step(data['spikes'][i],local_actuation_from_host(snapshot),stream_ids=('organism',))
            match+=int(np.array_equal(out.activity,data['shadow'][i]))
        r=dict(ticks=n,identical_frames=match,exact=match==n)
        if m["schema"]==2:
            r["graph_exact"]=shadow.graph()==m["final_graph"] and shadow.graph_digest()==m["graph_digest"]
            r["exact"]=r["exact"] and r["graph_exact"]
        return r
