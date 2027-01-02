"""R24 exact same-row signed group maxima with native stock-ratio certificate."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations,product
import time,math
import numpy as np
from .slab_anchor_envelope import SlabAnchorSession,GROUP_INDEX_BYTES,ZONE_INDEX_BYTES
from .orthogonal_anchor import OrthogonalQuery,up,down
from .repeated_interaction import _DeltaQuery,U32,U64,TINY32,_ids
from .role_screen import _gamma,_frozen_typed
from .multi_screen import _upper_norm64
from .slab import authorized_runs
from ziwago.memory.native_knowledge_core import PAIRS

JOINT_BLOCK_GROUP_BYTES=17  # two float64 maxima, bool validity
PATTERN_VALUE_BYTES=4

def pattern_metadata_bytes(k):
    return 16+2*len(k[0])

def patterns_for(active,full):
    roles=tuple(sorted(active));out=[]
    for n in range(1,len(roles)+1):
        for mask in combinations(roles,n):
            ids,pairs=_ids(mask);ids=tuple(sorted(ids))
            if full:
                signs=product((-1,1),repeat=len(ids))
            else:
                def compact():
                    for rs in product((-1,1),repeat=len(mask)):
                        r=dict(zip(mask,rs))
                        yield tuple(r[i]if i<3 else r[PAIRS[i-3][0]]*r[PAIRS[i-3][1]]for i in ids)
                signs=compact()
            out.extend((ids,tuple(ss))for ss in signs)
    if len(set(out))!=len(out)or len(out)>94:raise RuntimeError('invalid bounded patterns')
    return tuple(out)

@dataclass(frozen=True,eq=False)
class JointBlock:
    source_ratio_max:np.ndarray
    anchor_quotient_max:np.ndarray
    valid:np.ndarray
    @property
    def logical_bytes(self):return self.source_ratio_max.nbytes+self.anchor_quotient_max.nbytes+self.valid.nbytes

@dataclass(frozen=True,eq=False)
class JointSummary:
    patterns:dict
    blocks:dict
    build_bytes:int
    build_macs:int
    @property
    def logical_bytes(self):
        return sum(v.nbytes+pattern_metadata_bytes(k)for k,v in self.patterns.items())+sum(x.logical_bytes for x in self.blocks.values())

@dataclass(frozen=True,eq=False)
class JointQuery:
    base:object
    sign:int
    scale:float
    residual_norm_upper:float
    rho_diff_upper:float
    den_scale_lower:float
    valid:bool
    work_bytes:int
    @property
    def relative_delta(self):return self.base.relative_delta
    @property
    def chord(self):return self.base.chord if isinstance(self.base,OrthogonalQuery)else self.base

@dataclass(frozen=True,eq=False)
class JointBatch:
    slab:object
    patterns:int
    joint_summary_bytes:int
    joint_build_local_bytes:int
    joint_build_macs:int
    joint_build_rows:int
    joint_build_groups:int
    joint_build_blocks:int
    joint_build_cpu_ms:float
    joint_query_work_bytes:int
    joint_query_cpu_ms:float
    joint_scan_bytes:int
    joint_bound_cpu_ms:float
    joint_valid_groups:int
    joint_pruned_groups:int
    joint_fallback_groups:int
    joint_unsupported_groups:int
    independent_groups:int
    def __getattr__(self,name):return getattr(self.slab,name)

def build_joint_summary(blocks,starts,ends,full,requested_patterns=None):
    """Same-row joint maxima, never sum independent source extrema."""
    starts=np.asarray(starts,dtype=np.int64);ends=np.asarray(ends,dtype=np.int64)
    active=tuple(i for i in blocks if i<3)
    if requested_patterns is None:patterns=patterns_for(active,full)
    else:
        patterns=tuple(requested_patterns)
        if len(patterns)>94 or len(set(patterns))!=len(patterns):raise ValueError('unsupported explicit joint pattern inventory')
        for ids,signs in patterns:
            roles=tuple(i for i in ids if i<3);wanted,_=_ids(roles)
            if not roles or not set(roles)<=set(active)or tuple(sorted(wanted))!=ids or len(ids)!=len(signs)or any(s not in (-1,1)for s in signs):raise ValueError('unsupported explicit joint pattern')
    if not len(starts):
        if blocks or len(ends):raise ValueError('invalid empty source-summary scope')
        return JointSummary({}, {},0,0)
    if starts.shape!=ends.shape or starts[0]!=0 or np.any(starts[1:]!=ends[:-1])or np.any(ends<=starts):raise ValueError('joint groups must cover contiguous authorized anchor')
    if not patterns:return JointSummary({}, {},0,0)
    used=tuple(sorted({i for k in patterns for i in k[0]}))
    n=int(ends[-1]);meta={};row_hi={};row_neg_hi={};build=0
    for i in used:
        b=blocks[i]
        if len(b.raw_dot32)!=n:raise ValueError('joint source scope mismatch')
        den32=b.query_norm32*b.norm32
        if den32.dtype!=np.float32 or not np.isfinite(den32).all():raise ValueError('unsafe stock anchor norm product')
        den=den32.astype(np.float64);valid=(den>1e-12)&(b.norm32>0)
        x=b.raw_dot32.astype(np.float64)/np.where(valid,den,1.)
        lo=down(x);hi=up(x)
        row_hi[i]=np.clip(hi,-1.,1.);row_neg_hi[i]=np.clip(-lo,-1.,1.)
        absx=np.maximum(np.abs(lo),np.abs(hi));ratio=up(b.norm64/np.where(valid,b.norm32.astype(np.float64),1.))
        if not np.isfinite(ratio).all()or not np.isfinite(absx).all():raise ValueError('unsafe joint source ratio')
        rb=np.maximum.reduceat(ratio,starts);xb=np.maximum.reduceat(absx,starts);vb=np.logical_and.reduceat(valid,starts)
        meta[i]=JointBlock(_frozen_typed(rb,np.float64),_frozen_typed(xb,np.float64),_frozen_typed(vb,np.bool_))
        # Explicit conservative logical proxy: prior stock data reads
        # (16B), den/raw/quotient/lo/hi/clips/ratio temporaries,
        # validity, reductions. Account read/write of each work array.
        build+=n*160+len(starts)*24
    # Certified batched signed incidence projection. All incidence
    # entries are exact 0/1 and interval endpoints satisfy |value|<=1.
    # At most six terms per column. Bound FP64 multiply/accumulate
    # error outward once AFTER contiguous group max (uniform error).
    ids=used;col={i:j for j,i in enumerate(ids)}
    row=np.column_stack([v for i in ids for v in (row_hi[i],row_neg_hi[i])]);inc=np.zeros((2*len(ids),len(patterns)),np.float64)
    for j,key in enumerate(patterns):
        for i,sgn in zip(*key):inc[2*col[i]+int(sgn==-1),j]=1.
    score=row@inc
    vmax=np.maximum.reduceat(score,starts,axis=0)
    err=float(up(float(up(_gamma(2*row.shape[1]+4,U64)))*len(ids)+16*U64))
    vmax=up(vmax+err)
    encoded=np.nextafter(vmax.astype(np.float32),np.float32(np.inf))
    if not np.isfinite(encoded).all():raise ValueError('unsafe joint pattern envelope')
    values={k:_frozen_typed(encoded[:,j],np.float32)for j,k in enumerate(patterns)}
    # Logical data proxy: interval vector assembly read/write plus
    # matmul input, incidence build/read, matrix output and group
    # reduction, outward max correction/compact write. Report explicit
    # padded multiply/accumulate count separately, not physical bytes.
    build+=3*row.nbytes+2*inc.nbytes+2*score.nbytes+starts.nbytes+5*vmax.nbytes+2*encoded.nbytes
    return JointSummary(values,meta,build,n*row.shape[1]*len(patterns))

def joint_query(base):
    c=base.chord if isinstance(base,OrthogonalQuery)else base
    if not isinstance(c,_DeltaQuery):raise ValueError('checked native anchor query')
    a32=float(c.anchor.query_norm32);q32=float(c.norm32)
    def bad(work=0):return JointQuery(base,1,0.,0.,0.,0.,False,work)
    if min(a32,q32)<1e-12:return bad()
    lam=q32/a32
    if not math.isfinite(lam)or lam>1e6:return bad()
    a=c.anchor.query.astype(np.float64);q=c.query.astype(np.float64);work=a.nbytes+q.nbytes
    sign=1 if float(np.dot(a,q))>=0 else -1  # actual sign, either sign is sound
    r=q-sign*lam*a;work+=3*r.nbytes
    try:rn=2.*float(_upper_norm64(r*.5))
    except ValueError:return bad(work)
    fac=float(up(_gamma(4,U64)));err=float(up(fac*float(up(c.norm64+float(up(lam*c.anchor.query_norm64))))))
    rn=float(up(rn+err))
    # Actual lambda may be a rounded FP64 ratio; bound lambda*Da/Dq
    # directly using literal stock norm32 values and outward FP32
    # multiplication relative errors (normal valid denominator only).
    one_lo=float(down(1.-U32));one_hi=float(up(1.+U32))
    product_lo=float(down(lam*a32));product_hi=float(up(lam*a32))
    dlo=float(down(q32*one_lo));dhi=float(up(q32*one_hi))
    if dlo<=0:return bad(work)
    rho_lo=float(down(float(down(product_lo*one_lo))/dhi));rho_hi=float(up(float(up(product_hi*one_hi))/dlo))
    rho=max(0.,float(up(1.-rho_lo)),float(up(rho_hi-1.)))
    if not all(math.isfinite(v)for v in(rn,rho,dlo)):return bad(work)
    return JointQuery(base,sign,lam,rn,rho,dlo,True,work)

def group_transfer_upper(meta,slab_block,context,a,e):
    """Uniform native score transfer error over actual same-row group."""
    if not isinstance(context,JointQuery)or not context.valid:raise ValueError('valid joint current query required')
    c=context.chord;d=c.query.size;g=float(up(_gamma(2*d+4,U32)));under=8.*(2*d+4)*TINY32
    nmin=slab_block.min_norm32[a:e];den_min32=nmin*c.norm32
    if den_min32.dtype!=np.float32 or not np.isfinite(den_min32).all():raise ValueError('unsafe current stock norm product range')
    den_min=den_min32.astype(np.float64);valid=meta.valid[a:e]&(den_min>1e-12)
    den=np.where(valid,den_min,1.)
    ratio=up(meta.source_ratio_max[a:e]/context.den_scale_lower)
    base=up(context.rho_diff_upper*meta.anchor_quotient_max[a:e])
    residual=up(context.residual_norm_upper*ratio)
    norms=up(up(context.scale*c.anchor.query_norm64)+c.norm64)
    errors=up(up(g*norms)*ratio);errors=up(errors+up(up(under*up(context.scale+1.))/den))
    current_mag=up(up(c.norm64*ratio)+up(up(g*c.norm64)*ratio));current_mag=up(current_mag+up(under/den))
    div=up(up(U32*current_mag)+8*TINY32)
    total=up(up(up(base+residual)+errors)+div)
    if not np.isfinite(total).all():raise ValueError('unsafe joint transfer interval')
    return total,valid

def group_joint_upper(summary,slab,contexts,a,e):
    ids=tuple(sorted(contexts));key=(ids,tuple(contexts[i].sign for i in ids))
    if not ids or key not in summary.patterns or not all(contexts[i].valid for i in ids):
        return np.ones(e-a,np.float64),np.zeros(e-a,bool),0,True
    u=summary.patterns[key][a:e].astype(np.float64);valid=np.ones(e-a,bool);local=(e-a)*PATTERN_VALUE_BYTES+pattern_metadata_bytes(key)
    for i in ids:
        err,ok=group_transfer_upper(summary.blocks[i],slab.blocks[i],contexts[i],a,e);u=up(u+err);valid&=ok
        # Joint two ratios + valid and R23 stock norm minimum.
        local+=(e-a)*(JOINT_BLOCK_GROUP_BYTES+4)
    u=np.minimum(1.,up(u/len(ids)+8e-15));u=np.where(valid,u,1.)
    return u,valid,local,False

def contiguous_true_runs(mask):
    ix=np.flatnonzero(mask)
    if not len(ix):return ()
    cut=np.flatnonzero(np.diff(ix)!=1)+1
    return tuple((int(z[0]),int(z[-1])+1)for z in np.split(ix,cut))

class JointSignedSlabSession(SlabAnchorSession):
    """Joint-first group rejection, then original R23 independent fallback."""
    def __init__(self,bank,*,max_anchor_bytes,group_size=64,patterns='compact'):
        super().__init__(bank,max_anchor_bytes=max_anchor_bytes,group_size=group_size,bound='orthogonal')
        if patterns not in ('compact','full'):raise ValueError('bounded patterns: compact or full')
        self.full_patterns=patterns=='full'
    def _pattern_keys(self,active):
        return patterns_for(active,self.full_patterns)
    def _extra_anchor_bytes(self,offsets,ids):
        n=sum((e-a+self.group_size-1)//self.group_size for _,a,e in offsets)
        extra=super()._extra_anchor_bytes(offsets,ids)
        if not n:return extra
        patterns=self._pattern_keys(tuple(i for i in ids if i<3));used={i for k in patterns for i in k[0]}
        return extra+n*(len(patterns)*PATTERN_VALUE_BYTES+len(used)*JOINT_BLOCK_GROUP_BYTES)+sum(pattern_metadata_bytes(k)for k in patterns)
    def _build_joint(self,blocks,starts,ends,keys):
        return build_joint_summary(blocks,starts,ends,self.full_patterns,keys)
    def _prepare_anchor_extra(self,blocks,offsets):
        extra=super()._prepare_anchor_extra(blocks,offsets);st=time.process_time_ns();m=self._joint_metrics
        self._joint=self._build_joint(blocks,self._slab.start,self._slab.end,self._pattern_keys(tuple(i for i in blocks if i<3)))
        m['summary_bytes']=self._joint.logical_bytes;m['patterns']=len(self._joint.patterns);m['build_bytes']=self._joint.build_bytes;m['build_macs']=self._joint.build_macs;m['build_rows']=int(self._slab.end[-1])if len(self._slab.end)else 0;m['build_groups']=len(self._slab.start);m['build_blocks']=len(self._joint.blocks);m['build_cpu']=(time.process_time_ns()-st)/1e6
        return extra+self._joint.logical_bytes
    def _query_certificate(self,anchor,query):
        base=super()._query_certificate(anchor,query);st=time.process_time_ns();c=joint_query(base);m=self._joint_metrics;m['query_bytes']+=c.work_bytes;m['query_cpu']+=(time.process_time_ns()-st)/1e6
        return c
    def _anchor_bound(self,anchor,context,a,e):
        return super()._anchor_bound(anchor,context.base,a,e)
    def _selected_subruns(self,ctx,offsets,anchors,contexts):
        if len(anchors)!=1:raise ValueError('one explicit current joint slab')
        s=self._slab;c=contexts[0];runs=[];pruned=local=0;m=self._slab_metrics;jm=self._joint_metrics
        if not c:return (),0,0
        base={i:x.base for i,x in c.items()}
        t=time.process_time_ns();local+=len(s.zone_offsets)*ZONE_INDEX_BYTES
        for run in authorized_runs(s.zone_offsets,ctx.selection):
            a,e=run[0][1],run[-1][2];st=time.process_time_ns()
            try:u,valid,lb,unsupported=group_joint_upper(self._joint,s,c,a,e)
            except ValueError:
                # Any uncertified arithmetic must not prune a group.
                u=np.ones(e-a,np.float64);valid=np.zeros(e-a,bool);lb=(e-a)*(PATTERN_VALUE_BYTES+len(c)*(JOINT_BLOCK_GROUP_BYTES+4));unsupported=True
            joint_keep=(~valid)|(u>=ctx.threshold)
            jm['valid']+=int(valid.sum());jm['pruned']+=int((~joint_keep).sum());jm['fallback']+=int((~valid).sum());jm['unsupported']+=int(unsupported)*(e-a)
            jm['scan_bytes']+=lb;jm['bound_cpu']+=(time.process_time_ns()-st)/1e6;local+=lb
            # Only groups surviving the joint screen are sent to the
            # independent R23 group upper; no skipped summary gather.
            keep=joint_keep.copy()
            for lo,hi in contiguous_true_runs(joint_keep):
                v,lb=self._independent_group_upper(base,a+lo,a+hi);local+=lb;jm['independent']+=hi-lo;keep[lo:hi]=v>=ctx.threshold
            m['screened']+=len(keep);m['pruned']+=int((~keep).sum())
            local+=(e-a)*16+int(keep.sum())*GROUP_INDEX_BYTES
            pruned+=int(np.sum((s.end[a:e]-s.start[a:e])[~keep]));runs.extend(self._group_runs_from_keep(a,e,keep))
        m['rows_pruned']+=pruned;m['scan_bytes']+=local;m['bound_cpu']+=(time.process_time_ns()-t)/1e6
        return tuple(runs),pruned,local
    def read_sequence(self,requests,*,grouped_qualification=False):
        if hasattr(self,'_joint_metrics'):raise RuntimeError('caller serialization required')
        m=dict(summary_bytes=0,patterns=0,build_bytes=0,build_macs=0,build_rows=0,build_groups=0,build_blocks=0,build_cpu=0.,query_bytes=0,query_cpu=0.,scan_bytes=0,bound_cpu=0.,valid=0,pruned=0,fallback=0,unsupported=0,independent=0)
        self._joint_metrics=m
        try:b=super().read_sequence(requests,grouped_qualification=grouped_qualification)
        finally:
            del self._joint_metrics
            if hasattr(self,'_joint'):del self._joint
        return JointBatch(b,m['patterns'],m['summary_bytes'],m['build_bytes'],m['build_macs'],m['build_rows'],m['build_groups'],m['build_blocks'],m['build_cpu'],m['query_bytes'],m['query_cpu'],m['scan_bytes'],m['bound_cpu'],
                          m['valid'],m['pruned'],m['fallback'],m['unsupported'],m['independent'])
