"""R23 exact threshold-only contiguous authorized anchor slab summaries."""
from __future__ import annotations
from dataclasses import dataclass
import time,math
import numpy as np
from .repeated_interaction import RepeatedInteractionSession,_DeltaQuery,U32,TINY32
from .orthogonal_anchor import OrthogonalAnchorSession,OrthogonalQuery,up,down
from .role_screen import _gamma,_frozen_typed
from .slab import authorized_runs
from ziwago.memory.native_knowledge_core import frozen,integer

GROUP_BLOCK_BYTES=28
GROUP_BUILD_READ_WRITE_BYTES=36
GROUP_INDEX_BYTES=24
ZONE_INDEX_BYTES=24

@dataclass(frozen=True,eq=False)
class GroupBlock:
    min_dot:np.ndarray
    max_dot:np.ndarray
    min_abs_dot:np.ndarray
    min_norm32:np.ndarray
    max_norm32:np.ndarray
    max_norm64:np.ndarray
    @property
    def logical_bytes(self):return sum(x.nbytes for x in (self.min_dot,self.max_dot,self.min_abs_dot,self.min_norm32,self.max_norm32,self.max_norm64))

@dataclass(frozen=True,eq=False)
class SlabGroups:
    start:np.ndarray
    end:np.ndarray
    zone:np.ndarray
    zone_offsets:tuple
    blocks:dict
    build_bytes:int
    @property
    def logical_bytes(self):return self.start.nbytes+self.end.nbytes+self.zone.nbytes+len(self.zone_offsets)*ZONE_INDEX_BYTES+sum(x.logical_bytes for x in self.blocks.values())

@dataclass(frozen=True,eq=False)
class SlabBatch:
    items:tuple
    anchor_retained_bytes:int
    validation_cpu_ms:float
    qualification_censuses:int
    qualification_mode:str
    qualification_cpu_ms:float
    qualification_source_bytes:int
    orthogonal_contexts:int
    fallback_contexts:int
    orthogonal_rows:int
    fallback_rows:int
    orthogonal_query_work_bytes:int
    orthogonal_bound_cpu_ms:float
    orthogonal_context_cpu_ms:float
    group_summary_bytes:int
    group_build_local_bytes:int
    group_build_cpu_ms:float
    group_scan_bytes:int
    group_bound_cpu_ms:float
    groups_screened:int
    groups_pruned:int
    rows_group_pruned:int
    groups_false_surviving:int
    row_observation_bytes:int
    group_fallback_blocks:int

def groups_layout(offsets,size):
    starts=[];ends=[];zones=[];zo=[]
    for z,a,e in offsets:
        g0=len(starts)
        for j in range(a,e,size):starts.append(j);ends.append(min(j+size,e));zones.append(z)
        zo.append((z,g0,len(starts)))
    return starts,ends,zones,tuple(zo)

def group_summary(anchor,starts,ends):
    if len(starts)!=len(ends)or any(not 0<=a<e<=len(anchor.raw_dot32)for a,e in zip(starts,ends)):raise ValueError('invalid contiguous groups')
    arrays=[np.empty(len(starts),np.float32)for _ in range(5)];n64=np.empty(len(starts),np.float64)
    for j,(a,e) in enumerate(zip(starts,ends)):
        dot=anchor.raw_dot32[a:e];n=anchor.norm32[a:e]
        arrays[0][j]=np.min(dot);arrays[1][j]=np.max(dot);arrays[2][j]=np.min(np.abs(dot))
        arrays[3][j]=np.min(n);arrays[4][j]=np.max(n);n64[j]=np.max(anchor.norm64[a:e])
    if not all(np.isfinite(v).all()for v in (*arrays,n64))or np.any(arrays[3]<0.)or np.any(n64<0.):raise ValueError('unsafe group summary')
    return GroupBlock(*(frozen(v)for v in arrays),_frozen_typed(n64,np.float64))

def _denominator_upper(raw,mag,qnorm32,lo,hi):
    """Monotonic stock norm product range; signed division and zero-case."""
    dli=lo*qnorm32;dui=hi*qnorm32
    if dli.dtype!=np.float32 or dui.dtype!=np.float32 or not np.isfinite(dli).all()or not np.isfinite(dui).all():raise ValueError('unsafe stock group norm product')
    dl=dli.astype(np.float64);du=dui.astype(np.float64)
    valid=du>1e-12;zpossible=dl<=1e-12
    # If some rows may pass cutoff yet lower endpoint fails, use the
    # universal positive cutoff as conservative denominator lower bound.
    lower=np.where(valid,np.maximum(dl,1e-12),1.);upper=np.where(valid,du,1.)
    den=np.where(raw>=0.,lower,upper)
    u=up(up(up(raw/den)+up(U32*up(mag/lower)))+8*TINY32)
    u=np.where(valid,u,0.);u=np.where(zpossible,np.maximum(u,0.),u)
    if not np.isfinite(u).all():raise ValueError('unsafe group cosine upper')
    return np.clip(u,-1.,1.)

def chord_group_upper(block,ctx,a,e):
    if not isinstance(ctx,_DeltaQuery):raise ValueError('checked chord group context required')
    d=ctx.query.size;g=float(up(_gamma(2*d+4,U32)));pn=block.max_norm64[a:e];under=8.*(2*d+4)*TINY32
    ea=up(up(g*up(pn*ctx.anchor.query_norm64))+under);eq=up(up(g*up(pn*ctx.norm64))+under)
    raw=up(block.max_dot[a:e].astype(np.float64)+up(pn*ctx.delta_upper));raw=up(up(raw+ea)+eq)
    mag=up(up(pn*ctx.norm64)+eq)
    return _denominator_upper(raw,mag,ctx.norm32,block.min_norm32[a:e],block.max_norm32[a:e])

def orthogonal_group_upper(block,ctx,a,e):
    if not isinstance(ctx,OrthogonalQuery)or not ctx.valid:raise ValueError('valid orthogonal group context required')
    c=ctx.chord;d=c.query.size;g=float(up(_gamma(2*d+4,U32)));pn=block.max_norm64[a:e];under=8.*(2*d+4)*TINY32
    ea=up(up(g*up(pn*c.anchor.query_norm64))+under);eq=up(up(g*up(pn*c.norm64))+under)
    md=block.min_dot[a:e].astype(np.float64);xd=block.max_dot[a:e].astype(np.float64)
    # Group lower min absolute prior dot and group upper max absolute dot.
    ablo=np.maximum(0.,down(block.min_abs_dot[a:e].astype(np.float64)-ea));abhi=up(np.maximum(np.abs(md),np.abs(xd))+ea)
    lowproj=np.maximum(0.,down(np.maximum(0.,down(ablo*ablo))/ctx.a2_upper))
    perp=up(np.sqrt(np.maximum(0.,up(up(pn*pn)-lowproj))));s=up(abhi/ctx.a2_lower)
    # Sign of t determines which actual stock-dot extreme is safe.
    raw=up(ctx.t*(xd if ctx.t>=0 else md));raw=up(raw+up(abs(ctx.t)*ea))
    raw=up(raw+up(ctx.residual_norm_upper*perp));raw=up(raw+up(ctx.residual_parallel_upper*s));raw=up(raw+eq)
    mag=up(up(pn*c.norm64)+eq)
    return _denominator_upper(raw,mag,c.norm32,block.min_norm32[a:e],block.max_norm32[a:e])

class SlabAnchorSession(OrthogonalAnchorSession):
    """Optional exact slab threshold rejection before original per-row bound."""
    def __init__(self,bank,*,max_anchor_bytes,group_size=16,bound='chord'):
        super().__init__(bank,max_anchor_bytes=max_anchor_bytes,mode='orthogonal')
        if type(group_size)is not int or group_size not in (16,64):raise ValueError('explicit slab group size 16 or64')
        if bound not in ('chord','orthogonal'):raise ValueError('explicit slab bound mode')
        self.group_size=group_size;self.bound=bound
    def _extra_anchor_bytes(self,offsets,ids):
        n=sum((e-a+self.group_size-1)//self.group_size for _,a,e in offsets)
        return n*(GROUP_INDEX_BYTES+GROUP_BLOCK_BYTES*len(ids))+len(offsets)*ZONE_INDEX_BYTES
    def _prepare_anchor_extra(self,blocks,offsets):
        t=time.process_time_ns();a,e,z,zo=groups_layout(offsets,self.group_size)
        packed={i:group_summary(b,a,e)for i,b in blocks.items()}
        # Each summary reduction reads actual prior dot min/max/abs-min,
        # stock norms min/max and max outward norm. Charge all passes
        # plus the absolute-dot temporary write/read (8 bytes/row/block).
        build=sum(len(b.raw_dot32)*GROUP_BUILD_READ_WRITE_BYTES for b in blocks.values())
        s=SlabGroups(_frozen_typed(a,np.int64),_frozen_typed(e,np.int64),_frozen_typed(z,np.int64),zo,packed,build)
        self._slab=s;m=self._slab_metrics;m['summary_bytes']=s.logical_bytes;m['build_bytes']=build;m['build_cpu']=(time.process_time_ns()-t)/1e6
        return s.logical_bytes
    def _query_certificate(self,anchor,query):
        return RepeatedInteractionSession._query_certificate(self,anchor,query)if self.bound=='chord'else super()._query_certificate(anchor,query)
    def _anchor_bound(self,anchor,context,a,e):
        return RepeatedInteractionSession._anchor_bound(self,anchor,context,a,e)if self.bound=='chord'else super()._anchor_bound(anchor,context,a,e)
    def _independent_group_upper(self,c,a,e):
        s=self._slab;m=self._slab_metrics;u=np.zeros(e-a,np.float64);local=0
        for i,di in c.items():
            b=s.blocks[i]
            if isinstance(di,OrthogonalQuery):
                if di.valid:
                    try:v=orthogonal_group_upper(b,di,a,e)
                    except ValueError:v=chord_group_upper(b,di.chord,a,e);m['fallback_blocks']+=e-a;local+=(e-a)*GROUP_BLOCK_BYTES
                else:v=chord_group_upper(b,di.chord,a,e);m['fallback_blocks']+=e-a
            else:v=chord_group_upper(b,di,a,e)
            u+=v;local+=(e-a)*GROUP_BLOCK_BYTES
        return np.minimum(1.,u/len(c)+8e-15),local
    def _group_runs_from_keep(self,a,e,keep):
        s=self._slab;runs=[];rr=[]
        for g in np.flatnonzero(keep):
            ix=a+int(g);z=int(s.zone[ix]);ga=int(s.start[ix]);ge=int(s.end[ix])
            # Never bridge a pruned or dormant gap.
            if rr and rr[-1][2]!=ga:runs.append(tuple(rr));rr=[]
            if rr and rr[-1][0]==z:rr[-1]=(z,rr[-1][1],ge)
            else:rr.append((z,ga,ge))
        if rr:runs.append(tuple(rr))
        return runs
    def _selected_subruns(self,ctx,offsets,anchors,contexts):
        if len(anchors)!=1:raise ValueError('one explicit current slab anchor')
        s=self._slab;c=contexts[0];runs=[];pruned=local=0;m=self._slab_metrics
        if not c:return (),0,0
        t=time.process_time_ns();local+=len(s.zone_offsets)*ZONE_INDEX_BYTES
        for run in authorized_runs(s.zone_offsets,ctx.selection):
            a,e=run[0][1],run[-1][2];u,lb=self._independent_group_upper(c,a,e);local+=lb;keep=u>=ctx.threshold
            m['screened']+=len(keep);m['pruned']+=int((~keep).sum())
            # Metadata for all actually selected groups only.
            local+=(e-a)*16+int(keep.sum())*GROUP_INDEX_BYTES
            pruned+=int(np.sum((s.end[a:e]-s.start[a:e])[~keep]))
            runs.extend(self._group_runs_from_keep(a,e,keep))
        m['rows_pruned']+=pruned;m['scan_bytes']+=local;m['bound_cpu']+=(time.process_time_ns()-t)/1e6
        return tuple(runs),pruned,local
    def _observe_row_screen(self,a,e,upper,threshold):
        s=self._slab;lo=int(np.searchsorted(s.start,a));hi=int(np.searchsorted(s.start,e))
        if lo>=hi or s.start[lo]!=a or s.end[hi-1]!=e:raise RuntimeError('row screen not aligned with actual source groups')
        starts=s.start[lo:hi]-a;mx=np.maximum.reduceat(upper,starts)
        self._slab_metrics['false_survivors']+=int((mx<threshold).sum())
        # Explicit diagnostic local traffic; no use in source score/rank.
        self._slab_metrics['observe_bytes']+=upper.nbytes+2*starts.nbytes+2*mx.nbytes+16*math.ceil(math.log2(len(s.start)+1))
    def read_sequence(self,requests,*,grouped_qualification=False):
        if hasattr(self,'_slab_metrics'):raise RuntimeError('caller serialization required')
        m=dict(summary_bytes=0,build_bytes=0,build_cpu=0.,scan_bytes=0,bound_cpu=0.,screened=0,pruned=0,rows_pruned=0,false_survivors=0,observe_bytes=0,fallback_blocks=0)
        self._slab_metrics=m
        try:b=super().read_sequence(requests,grouped_qualification=grouped_qualification)
        finally:
            del self._slab_metrics
            if hasattr(self,'_slab'):del self._slab
        return SlabBatch(b.items,b.anchor_retained_bytes,b.validation_cpu_ms,b.qualification_censuses,b.qualification_mode,b.qualification_cpu_ms,b.qualification_source_bytes,
            b.orthogonal_contexts,b.fallback_contexts,b.orthogonal_rows,b.fallback_rows,b.orthogonal_query_work_bytes,b.orthogonal_bound_cpu_ms,b.orthogonal_context_cpu_ms,
            m['summary_bytes'],m['build_bytes'],m['build_cpu'],m['scan_bytes'],m['bound_cpu'],m['screened'],m['pruned'],m['rows_pruned'],m['false_survivors'],m['observe_bytes'],m['fallback_blocks'])
