"""GEO12b exact ephemeral construction of supplied literal prefix codes.

No graph traversal, inferred node, persistent memo, or authority. Cache numeric
intermediates only during one caller-supplied prefix batch, then discard.
"""
from dataclasses import dataclass
import math
import numpy as np
from .taxonomy_lineage_geometry import checked_prefix,_direction,_slots,LineageGeometry

@dataclass(frozen=True)
class PrefixBatchResult:
    codes:np.ndarray
    requested_count:int
    unique_literal_slices:int
    direct_hash_calls:int
    actual_hash_calls:int
    intermediate_numeric_bytes:int
    output_numeric_bytes:int


def _next_unit(u,p,width,seed,scale,rotor):
    # Same exact operation order as taxonomy_lineage_geometry._nested loop.
    i=len(p)-1;h=_direction(p,width,seed,'nested');theta=math.sqrt(2)*math.exp(-scale*i)
    if rotor:
        v=h-u*np.dot(u,h);nv=np.linalg.norm(v)
        if nv<1e-12:
            v=np.zeros(width);v[np.argmin(np.abs(u))]=1.;v-=u*np.dot(u,v);nv=np.linalg.norm(v)
            if nv<1e-12:raise ValueError('no local tangent direction')
        v/=nv;u=math.cos(theta)*u+math.sin(theta)*v
    else:u=u+theta*h
    u/=np.linalg.norm(u);return u


def _sum_intermediate(parent,p,width,seed,trend):
    z=parent.copy() if parent is not None else np.zeros(width);z+=trend**(len(p)-1)*_direction(p,width,seed,'prefix-sum');return z


def _slot_intermediate(parent,p,width,seed,weights,bounds):
    z=parent.copy() if parent is not None else np.zeros(width);i=len(p)-1;left,right=bounds[i:i+2];z[left:right]=math.sqrt(weights[i])*_direction(p,right-left,seed,'rank-slot');return z


def encode_prefix_batch(model,prefixes):
    if not isinstance(model,LineageGeometry):raise ValueError('unsupported direct chart')
    ps=tuple(checked_prefix(p) for p in prefixes)
    if not ps:raise ValueError('empty supplied prefix batch')
    mode=model.mode;w=model.width;seed=model.seed;v=model.variant;mixed=mode=='mixed_rotor_slots';a={};b={};calls=0
    slotbounds=_slots(w-w//2 if mixed else w) if mode in ('euclidean_rank_slots','mixed_rotor_slots') else None
    weights=np.ones(7) if mixed else model.metadata[2:9]
    for p in ps:
        for k in range(1,len(p)+1):
            q=p[:k]
            if q in a:continue
            parent=q[:-1];ap=a.get(parent)
            if mode=='euclidean_prefix_sum':a[q]=_sum_intermediate(ap,q,w,seed,v);calls+=1
            elif mode=='euclidean_rank_slots':a[q]=_slot_intermediate(ap,q,w,seed,weights,slotbounds);calls+=1
            else:
                h=w//2 if mixed else w
                a[q]=_direction(q,h,seed,'nested').copy() if ap is None else _next_unit(ap,q,h,seed,v,rotor=mode!='hyperbolic_nested_add');calls+=1
                if mixed:b[q]=_slot_intermediate(b.get(parent),q,w-h,seed,weights,slotbounds);calls+=1
    if mode in ('euclidean_prefix_sum','euclidean_rank_slots'):out=np.stack([a[p] for p in ps])
    elif mixed:out=np.stack([np.r_[(v*len(p))*a[p],b[p]] for p in ps])
    else:out=np.stack([(v*len(p))*a[p] for p in ps])
    mem=sum(x.nbytes for x in a.values())+sum(x.nbytes for x in b.values());direct=sum(len(p) for p in ps)*(2 if mixed else 1);return PrefixBatchResult(out,len(ps),len(a),direct,calls,mem,out.nbytes)
