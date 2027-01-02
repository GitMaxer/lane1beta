"""GEO07 exact ephemeral/context-conditioned reading cache.

A read pin binds the complete FIT, pure CAL and mixed CAL bytes and the exact
conditional metric. It is an identity contract, *not* HKB authority or a claim
that the metric beat a baseline. Actual source/qualification owners must still
validate their receipts. Every cache result reconstructs GEO06 chart-group
accumulation order; no approximation, pruning, dropping of unsupported rows,
or hidden fallback. Context-zero factors are never read.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json
import numpy as np
from .geometry import EffectBatch,assert_independent_batches,_readonly,_finite,_contexts,_ids,_radii,_factor_d2,_flat_d2,_half_distance_sq
from .learned_orientation import _batch_digest
from .conditional_curvature import ConditionalCurvatureMetric,_common_inputs,_finish,_validate_fit


def _hash_json(value):return hashlib.sha256(json.dumps(value,separators=(',',':'),ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def metric_digest(metric:ConditionalCurvatureMetric):
    """Exact floating metric and source/effect identity; not source authority."""
    h=hashlib.sha256();h.update(json.dumps([metric.source_version,metric.evidence_digest,metric.dims,metric.signatures,metric.floor,list(metric.weights.shape)],separators=(',',':')).encode());h.update(np.asarray(metric.weights,dtype='<f8',order='C').tobytes());return h.hexdigest()


def _digest_valid(d):return isinstance(d,str) and len(d)==64 and all(c in '0123456789abcdef' for c in d)


@dataclass(frozen=True)
class ConditionalReadPin:
    source_version:str
    metric_sha256:str
    fit_sha256:str
    pure_cal_sha256:str
    mixed_cal_sha256:str
    pure_cal_rmse:float
    mixed_cal_rmse:float

    def __post_init__(self):
        if not isinstance(self.source_version,str) or not self.source_version.strip() or not all(_digest_valid(d) for d in (self.metric_sha256,self.fit_sha256,self.pure_cal_sha256,self.mixed_cal_sha256)):
            raise ValueError('complete FIT/CAL/metric source pin required')
        if not np.isfinite(self.pure_cal_rmse) or not np.isfinite(self.mixed_cal_rmse) or self.pure_cal_rmse<0 or self.mixed_cal_rmse<0:
            raise ValueError('CAL metric must be finite and supported')

    @classmethod
    def bind(cls,metric:ConditionalCurvatureMetric,fit:EffectBatch,pure_cal:EffectBatch,mixed_cal:EffectBatch):
        assert_independent_batches(fit,pure_cal,mixed_cal);_validate_fit(fit);_validate_fit(pure_cal)
        if len({metric.source_version,fit.source_version,pure_cal.source_version,mixed_cal.source_version})!=1:
            raise ValueError('source version differs across FIT/CAL pin')
        fit_digest=_batch_digest(fit)
        if metric.evidence_digest!=fit_digest or metric.evidence_ids!=fit.evidence_ids:
            raise ValueError('metric differs from exact pinned FIT evidence')
        if mixed_cal.context.shape[1]!=len(metric.charts) or np.any(np.sum(mixed_cal.context>0,axis=1)<2):
            raise ValueError('independent genuinely mixed CAL required')
        def error(b):
            pred=metric.squared_distance(b.left,b.right,b.context,source_version=b.source_version)
            return float(np.sqrt(np.average((pred-b.effect_squared)**2,weights=b.group_weights())))
        return cls(metric.source_version,metric_digest(metric),fit_digest,_batch_digest(pure_cal),_batch_digest(mixed_cal),error(pure_cal),error(mixed_cal))

    @property
    def digest(self):
        return _hash_json([self.source_version,self.metric_sha256,self.fit_sha256,self.pure_cal_sha256,self.mixed_cal_sha256,self.pure_cal_rmse,self.mixed_cal_rmse])

    def check(self,metric,*,source_version:str,pin_digest:str):
        if source_version!=self.source_version or metric.source_version!=source_version or pin_digest!=self.digest or metric.evidence_digest!=self.fit_sha256 or metric_digest(metric)!=self.metric_sha256:
            raise ValueError('stale or different conditional FIT/CAL/metric pin')


def pinned_direct(metric,pin,left,right,context,*,source_version,pin_digest):
    """Strong GEO06 direct comparator with identical pin validation."""
    pin.check(metric,source_version=source_version,pin_digest=pin_digest)
    return metric.squared_distance(left,right,context,source_version=source_version)


def _row_inputs(metric,left,right,context):
    l=_finite(left,'left coordinate');r=_finite(right,'right coordinate');c=_contexts(context,len(metric.charts))
    D=sum(metric.dims);K=len(metric.charts)
    if r.ndim==2 and r.shape[1]==D and l.shape in ((D,),r.shape) and c.shape in ((K,),(len(r),K)):
        return l,r,np.broadcast_to(c,(len(r),K))
    return None


def _direct_rows(metric,l,r,c):
    """Direct chart-by-chart baseline without redundant broadcast materialization."""
    out=np.zeros(len(r))
    for chart in dict.fromkeys(metric.charts):
        ids=[a for a,x in enumerate(metric.charts) if x==chart];mask=np.any(c[:,ids]>0,axis=1)
        if not np.any(mask):continue
        whole=bool(np.all(mask));left=l if l.ndim==1 or whole else l[mask];right=r if whole else r[mask]
        f=chart.squared_components(left,right);w=(c[:,ids] if whole else c[mask][:,ids])@metric.weights[ids];term=np.sum(f*w,axis=-1)
        if whole:out+=term
        else:out[mask]+=term
    return _finish(out,l,r,(len(r),))


def pinned_direct_strong(metric,pin,left,right,context,*,source_version,pin_digest):
    """No-cache stronger direct baseline: do not copy repeated query rows."""
    pin.check(metric,source_version=source_version,pin_digest=pin_digest)
    rows=_row_inputs(metric,left,right,context)
    if rows is None:return metric.squared_distance(left,right,context,source_version=source_version)
    return _direct_rows(metric,*rows)


def _groups_and_masks(metric,c):
    groups=[];needed={}
    for chart in dict.fromkeys(metric.charts):
        ids=[a for a,x in enumerate(metric.charts) if x==chart]
        mask=np.any(c[:,ids]>0,axis=1)
        if not np.any(mask):continue
        groups.append((chart,ids,mask))
        for j,k in enumerate(chart.curvatures):
            key=(j,k)
            if key in needed:needed[key]|=mask
            else:needed[key]=mask.copy()
    return groups,needed


def _accumulate(metric,c,groups,components):
    out=np.zeros(len(c))
    # Preserve the exact product-factor reduction and chart group order in
    # GEO06 direct. Sharing only factor distances must not change arithmetic.
    for chart,ids,mask in groups:
        whole=bool(np.all(mask))
        f=np.stack([components[(j,k)] if whole else components[(j,k)][mask] for j,k in enumerate(chart.curvatures)],axis=-1)
        w=(c[:,ids] if whole else c[mask][:,ids])@metric.weights[ids]
        term=np.sum(f*w,axis=-1)
        if whole:out+=term
        else:out[mask]+=term
    return out


def ephemeral_score(metric:ConditionalCurvatureMetric,pin:ConditionalReadPin,left,right,context,*,source_version:str,pin_digest:str):
    """No resident cache: every active (factor,curvature) distance computed once."""
    pin.check(metric,source_version=source_version,pin_digest=pin_digest)
    rows=_row_inputs(metric,left,right,context)
    if rows is not None:
        l,r,c=rows;shape=(len(r),)
        # Single chart has no overlapping factor computations to share; direct
        # row reading avoids building key masks and redundant broadcast copies.
        active=np.any(c>0,axis=0)
        if len({chart for chart,a in zip(metric.charts,active) if a})==1:return _direct_rows(metric,l,r,c)
    else:
        l,r,c,shape=_common_inputs(left,right,context,sum(metric.dims),len(metric.charts))
    groups,needed=_groups_and_masks(metric,c)
    if len(groups)==1:
        chart,ids,mask=groups[0];f=chart.squared_components(l,r);w=c[:,ids]@metric.weights[ids]
        return _finish(np.sum(f*w,axis=-1),l,r,shape)
    blocks_l=np.split(l,np.cumsum(metric.dims)[:-1],axis=-1);blocks_r=np.split(r,np.cumsum(metric.dims)[:-1],axis=-1)
    cache={}
    for (j,k),mask in needed.items():
        whole=bool(np.all(mask));a=blocks_l[j] if l.ndim==1 or whole else blocks_l[j][mask];b=blocks_r[j] if whole else blocks_r[j][mask]
        result=_factor_d2(a,b,k)
        if whole:cache[(j,k)]=result
        else:
            values=np.zeros(len(c));values[mask]=result;cache[(j,k)]=values
    return _finish(_accumulate(metric,c,groups,cache),l,r,shape)


def _read_bool(v):
    v=np.ascontiguousarray(v,dtype=np.bool_);return np.frombuffer(v.tobytes(),dtype=np.bool_).reshape(v.shape)


@dataclass(frozen=True,eq=False)
class _RadialField:
    radius:np.ndarray
    sine:np.ndarray
    valid:np.ndarray

    def __post_init__(self):
        object.__setattr__(self,'radius',_readonly(self.radius));object.__setattr__(self,'sine',_readonly(self.sine));object.__setattr__(self,'valid',_read_bool(self.valid))

    @property
    def numeric_nbytes(self):return self.radius.nbytes+self.sine.nbytes+self.valid.nbytes


def _prepare_radial(block,k):
    # Same canonical norm as direct, but retain a per-row validity mask rather
    # than refusing a bank containing coordinates needed only by other charts.
    # An active invalid row still refuses the whole score exactly like direct.
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        radius=np.linalg.norm(np.ascontiguousarray(block),axis=-1,keepdims=True)
        scaled=np.sqrt(abs(k))*radius[:,0]
    valid=np.isfinite(radius[:,0])&~((radius[:,0]<1e-140)&np.any(block!=0,axis=-1))
    valid&=(scaled<np.pi/2 if k>0 else scaled<=20.)
    sine=np.zeros(len(block));safe_radius=np.zeros_like(radius);safe_radius[valid]=radius[valid]
    sine[valid]=(np.sin if k>0 else np.sinh)(scaled[valid])
    return _RadialField(safe_radius,sine,valid)


def _bank_digest(coordinates,ids,source_version,pin_digest):
    h=hashlib.sha256();h.update(json.dumps([source_version,pin_digest,ids,list(coordinates.shape)],separators=(',',':'),ensure_ascii=False).encode());h.update(np.asarray(coordinates,dtype='<f8',order='C').tobytes());return h.hexdigest()


@dataclass(frozen=True,eq=False,init=False)
class ConditionalPreparedBank:
    """Immutable bank: raw factors stored once, radial fields per curved key.

    Supports one repeated query against all bank rows or row-aligned queries.
    No source-array duplication is necessary in the caller if the prepared bank
    replaces the raw numerical payload. Caller may retain raw arrays at extra
    RAM cost. Cache is keyed by exact FIT/pure/mixed CAL/metric/source and bank
    identity, to be checked against the current source-qualified owner at use.
    """
    metric:ConditionalCurvatureMetric
    pin:ConditionalReadPin
    candidate_ids:tuple[str,...]
    bank_sha256:str
    _blocks:tuple[np.ndarray,...]
    _radials:tuple[tuple[tuple[int,float],_RadialField],...]

    def __init__(self,metric,pin,coordinates,candidate_ids,*,source_version:str,pin_digest:str):
        pin.check(metric,source_version=source_version,pin_digest=pin_digest)
        points=_finite(coordinates,'source bank coordinates');ids=_ids(candidate_ids)
        if points.ndim!=2 or len(points)==0 or points.shape[1]!=sum(metric.dims) or len(ids)!=len(points):raise ValueError('one bank row and unique ID per candidate')
        blocks=tuple(_readonly(b) for b in np.split(points,np.cumsum(metric.dims)[:-1],axis=-1))
        keys=tuple(dict.fromkeys((j,k) for chart in metric.charts for j,k in enumerate(chart.curvatures) if k!=0))
        fields=tuple((key,_prepare_radial(blocks[key[0]],key[1])) for key in keys)
        object.__setattr__(self,'metric',metric);object.__setattr__(self,'pin',pin);object.__setattr__(self,'candidate_ids',ids);object.__setattr__(self,'bank_sha256',_bank_digest(points,ids,source_version,pin_digest));object.__setattr__(self,'_blocks',blocks);object.__setattr__(self,'_radials',fields)

    @property
    def raw_numeric_nbytes(self):return sum(x.nbytes for x in self._blocks)

    @property
    def numeric_nbytes(self):return self.raw_numeric_nbytes+sum(f.numeric_nbytes for _,f in self._radials)

    @property
    def source_id_utf8_bytes(self):return sum(len(x.encode('utf-8')) for x in self.candidate_ids)

    @property
    def radial_keys(self):return tuple(key for key,_ in self._radials)

    @property
    def invalid_rows_by_radial_key(self):return {key:int(np.sum(~field.valid)) for key,field in self._radials}

    def score(self,query,context,*,source_version:str,pin_digest:str,bank_digest:str):
        self.pin.check(self.metric,source_version=source_version,pin_digest=pin_digest)
        if bank_digest!=self.bank_sha256:raise ValueError('stale or different prepared candidate bank identity')
        q=_finite(query,'query coordinates');n=len(self.candidate_ids);D=sum(self.metric.dims)
        if q.shape not in ((D,),(n,D)):raise ValueError('query must be one cue or one row per bank candidate')
        c=_contexts(context,len(self.metric.charts))
        if c.shape not in ((len(self.metric.charts),),(n,len(self.metric.charts))):raise ValueError('one context or one per candidate required')
        c=np.broadcast_to(c,(n,len(self.metric.charts)))
        groups,needed=_groups_and_masks(self.metric,c);qblocks=np.split(q,np.cumsum(self.metric.dims)[:-1],axis=-1);radials=dict(self._radials);cache={}
        for (j,k),mask in needed.items():
            whole=bool(np.all(mask));l=qblocks[j] if q.ndim==1 or whole else qblocks[j][mask];r=self._blocks[j] if whole else self._blocks[j][mask]
            if k==0:result=_flat_d2(l,r)
            else:
                field=radials[(j,k)]
                if not np.all(field.valid if whole else field.valid[mask]):raise ValueError('active conditional chart has unsupported prepared candidate radius')
                lrad=_radii(l,k);scaled=np.sqrt(abs(k))*lrad[...,0];lsine=(np.sin if k>0 else np.sinh)(scaled)
                result=_half_distance_sq(l,r,lrad,field.radius if whole else field.radius[mask],lsine,field.sine if whole else field.sine[mask],k)
            if whole:cache[(j,k)]=result
            else:
                values=np.zeros(n);values[mask]=result;cache[(j,k)]=values
        d2=_finite(_accumulate(self.metric,c,groups,cache),'prepared conditional squared distance')
        if np.any(d2<0):raise ValueError('prepared conditional distance positivity violated')
        if np.any(d2==0):
            unequal=np.zeros(n,dtype=bool)
            for x,y in zip(qblocks,self._blocks):unequal|=np.any(x!=y,axis=-1)
            if np.any((d2==0)&unequal):raise ValueError('prepared conditional distinct coordinates collapsed')
        return d2
