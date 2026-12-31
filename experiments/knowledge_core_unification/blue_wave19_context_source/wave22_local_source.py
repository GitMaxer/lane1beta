"""Atomic localized revisions update a subset of tuples within one context.
Exact observed factor values and co-witness packets, never native answer IDs.
"""
from ..hkb.bound_world import paired
from ..blue_wave18_ca3_source_gate.gate import require

def revise(owner,context,axes,offset):
    _,body=owner.views();before=owner.digest();packets=[];events=set()
    for _,r in body._active.values():
        if r.context!=context:continue
        a=dict(r.after);x,y,z=(a[k].index(1.0)for k in axes)
        if y!=(x+offset)%3:continue
        a[axes[2]]=tuple(float(j==(z+1)%3)for j in range(3));events.add(r.event)
        packets.append(paired(r.event,r.group,r.partition,r.left,r.predicate,r.right,dict(r.before),a,place=(r.scope,r.context,r.time),revision=r.revision+1))
    require(len(packets)==2*len(events) and bool(events),'paired real localized revisions')
    for i in range(0,len(packets),256):owner.revise(tuple(packets[i:i+256]),expected_digest=owner.digest())
    require(owner.digest()!=before,'new actual M generation')
    return len(packets)
