"""Detached qualified concurrent branch-event lane; never a token vote.
The factual values are reconstructed from native membrane/current receipts.
The current HKB packet is an independent integrity oracle, not the output.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from experiments.knowledge_core_unification.yellow.y451.event import recover,opportunities
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin,TemporalMap,plan
from experiments.knowledge_core_unification.yellow.y437.audit import unpack

def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
@dataclass(frozen=True)
class Receipt:
    status:str
    reason:str
    source_pin:str
    generation:str
    map_sha:str
    packet_sha:str
    native_sha:str
    observed_slots:int
    assigned_slots:int
    observed_positive:int
    required_positive:int
    max_error:float|None
    values:bytes|None
    eventful_ticks:tuple
    # No native write or arbitrary token authority.
    delivery_permitted:bool=False

def admit(mapping,trees,qualified,memory,pin,run,*,max_error=1e-4):
    if type(pin) is not PacketPin:raise ValueError('independent source pin')
    # The current QPacket is revalidated and checked against independent pin.
    packet=qualified.validate(memory)
    pin.verify(qualified,memory)
    if type(mapping) is not TemporalMap or mapping!=plan(mapping.codecs,np.asarray(mapping.opportunities),support_version=mapping.support_version,method=mapping.method,min_active_facets=mapping.min_active_facets):raise ValueError('altered source-independent physical map')
    mapping.verify_trees(trees)
    if not np.isfinite(max_error) or not 0<max_error<=1e-3:raise ValueError('bound')
    if run.get('source')!=packet.source_pin or run.get('field_sha')!=packet.h_sha or tuple(run.get('source_address',()))!=qualified.address or not run.get('complete'):raise ValueError('native source/support receipt')
    frames=run['frames'];rows=run['rows'];n=len(frames)
    if type(run['physical_ticks']) is not int or run['physical_ticks']!=n or len(rows)!=2 or any(len(z)!=n for z in rows):raise ValueError('incomplete physical window')
    ticks=[f['tick'] for f in frames]
    if any(type(t) is not int for t in ticks) or any(b!=a+1 for a,b in zip(ticks,ticks[1:])):raise ValueError('physical clock discontinuity')
    for z,col in enumerate(rows):
        c=mapping.codecs[z];assigned=np.zeros((n,c.width),bool)
        for p,t,b in mapping.assignments[z]:assigned[t,c.electrodes[b]]=True
        for t,k in enumerate(col):
            if k['index']!=t or tuple(k['tick'])!=(ticks[t],ticks[t]):raise ValueError('branch/event clock mismatch')
            # Exact delivered and realized arrays independently decoded. Do not
            # treat unmatched doses as physical causal evidence.
            d=unpack(k['delivered']).reshape(-1);r=unpack(k['realized']).reshape(-1)
            if d.shape!=(c.width,) or r.shape!=d.shape or np.any(d[~assigned[t]]!=0) or not np.isfinite(d).all() or not np.isfinite(r).all():raise ValueError('unassigned or malformed native delivery')
    v,seen,qualified_slots,assigned=recover(mapping,trees,rows,frames,run['scale'],require_events=True)
    source=packet.h().reshape(2,128);support=source>0;observed=int(np.count_nonzero(seen&support));required=int(support.sum())
    er=float(np.max(abs(v-source)));eventful=opportunities(frames,trees[0].k)
    native_sha=digest([run['source'],run['field_sha'],run['scale'],frames,rows])
    if qualified_slots!=assigned:return Receipt('refused','missing_current_own_zone_event',packet.source_pin,qualified.generation,mapping.map_sha,packet.h_sha,native_sha,qualified_slots,assigned,observed,required,er,None,tuple(int(i) for i in np.flatnonzero(eventful.any(axis=(1,2)))))
    if er>max_error:return Receipt('refused','factual_resonance_mismatch',packet.source_pin,qualified.generation,mapping.map_sha,packet.h_sha,native_sha,qualified_slots,assigned,observed,required,er,None,tuple(int(i) for i in np.flatnonzero(eventful.any(axis=(1,2)))))
    # No filling, clipping, zeroing or direct copying from HKB: all 256
    # coordinates are the actual reconstructed physical estimates.
    pin.verify(qualified,memory)
    return Receipt('qualified_observation','complete_current_event_geometry',packet.source_pin,qualified.generation,mapping.map_sha,packet.h_sha,native_sha,qualified_slots,assigned,observed,required,er,v.astype('<f8').tobytes(),tuple(int(i) for i in np.flatnonzero(eventful.any(axis=(1,2)))))
