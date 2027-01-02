"""Read-only HKB effect witness -> bounded contextual orientation.

An external HKB observation reports an exact, pre-declared numeric *squared
outcome*. This adapter verifies its typed endpoints, context, time, interval,
and current source receipt; it does not certify external authenticity or that
the observation was a randomized intervention. Only the exact declared
measurement is used; no midpoint for uncertain/conflicting intervals.
FIT/CAL share no unordered entity pair, anchor (strict default), source group,
or coordinate witness group. A geometric candidate is never an HKB fact.
"""
from dataclasses import dataclass,field,replace
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from ..goa_orange.cross_space import Atlas,RigidMap,project_batch_current
from ..goa_orange_geometry.geometry import EffectBatch,ContextMetric,ProductChart
from ..goa_orange_geometry.learned_orientation import OrientedMetric,fit_basis
from ..goa_orange_geometry.reserved_orientation import ReservedOrientation,GrowthDecision
from .atlas_query import AtlasQueryBatch,AtlasQueryResult,rank_atlas_batch
from .interval_metric import IntervalOutcomeBatch


@dataclass(frozen=True)
class EffectPair:
    left_anchor:str
    right_anchor:str
    packet:bytes


@dataclass(frozen=True)
class EffectReceipt:
    request:EffectPair
    frame_sha:str
    pins:tuple
    roles:tuple
    groups:tuple[str,...]
    coordinate_pins:tuple
    coordinate_roles:tuple
    evidence_id:str


@dataclass(frozen=True,eq=False)
class ObservationSet:
    batch:EffectBatch|IntervalOutcomeBatch
    receipts:tuple[EffectReceipt,...]
    calls:int
    inspected:int
    anchor_ids:frozenset[str]
    pairs:frozenset[tuple[str,str]]
    groups:frozenset[str]


def _sha(b):return sha256(b).hexdigest()


def _qualify_map(body,atlas,map_):
    if type(body)is not KnowledgeBody or type(atlas)is not Atlas or type(map_)is not RigidMap:raise ValueError('typed current external HKB map required')
    if not map_.fit_anchors:raise ValueError('qualified map requires fit anchors')
    q=project_batch_current(body,atlas,map_,(map_.fit_anchors[0],))
    if q.status!='candidate_only':raise ValueError('stale or unqualified geometry: '+q.status)
    return q.hkb_calls,q.hkb_inspected


def _observations(body,atlas,map_,contexts,requests,*,predicate,axis,unit,interval_bounds=False):
    """Current observation reads. Caller already qualified map in this transaction."""
    req=tuple(requests)
    if not 1<=len(req)<=512 or any(type(r)is not EffectPair for r in req):raise ValueError('bounded explicit effect requests required')
    if not contexts or len(contexts)>16 or len(set(contexts))!=len(contexts) or not all(type(c)is str and c for c in contexts):raise ValueError('explicit context inventory required')
    if predicate not in body.roles or axis not in body.parameters or body.parameters[axis].unit!=unit or body.parameters[axis].dtype!='float64':raise ValueError('declared numeric effect schema required')
    region=atlas.region(map_.target)
    geometry_groups={p[2] for key in (map_.source,map_.target) for p in atlas.region(key).pins}
    group_seen=set();keys=set();pair_contexts=set();pairs=set();anchors=set();roles=[]
    left=[];right=[];shares=[];outcomes=[];highs=[];eids=[];groups=[];receipts=[];inspected=0
    for r in req:
        if r.left_anchor==r.right_anchor:raise ValueError('distinct effect endpoints required')
        try:p=region.point(r.left_anchor);q=region.point(r.right_anchor)
        except KeyError as e:raise ValueError('effect endpoints must be observed geometry') from e
        packet=Query.parse(r.packet)
        if len(packet.orientations)!=1 or packet.uncertain or packet.scope!=region.spec.scope or packet.time!=region.spec.time or packet.context not in contexts:raise ValueError('foreign or ambiguous effect context')
        o=packet.orientations[0]
        if (o.predicate,o.from_role,o.to_role,o.identity)!=(predicate,*body.roles[predicate],p.identity):raise ValueError('effect packet endpoint or role mismatch')
        canonical=packet.wire();key=_sha(canonical)
        pair=tuple(sorted((p.anchor,q.anchor)))
        if key in keys or (packet.context,pair)in pair_contexts:raise ValueError('replayed or reversed effect pair')
        keys.add(key);pair_contexts.add((packet.context,pair));pairs.add(pair);anchors.update(pair)
        f=body.read(canonical);inspected+=f.inspected
        if f.status!='observed' or f.identity!=q.identity or f.anchor!=q.anchor or len(f.events)!=1:raise ValueError('effect target not exactly witnessed')
        cells=[c for c in f.intervals if c[0]==axis]
        if len(cells)!=1:raise ValueError('effect measurement unavailable')
        _,status,got_unit,dtype,interval,support=cells[0]
        if status!='observed' or got_unit!=unit or dtype!='float64' or interval is None or not np.isfinite(interval).all() or interval[0]<0 or interval[1]<interval[0] or (not interval_bounds and interval[0]!=interval[1]):raise ValueError('exact nonnegative outcome squared required' if not interval_bounds else 'observed nonnegative outcome interval required')
        g=set(f.groups)
        if len(g)<2 or set(support)!=g or g&geometry_groups or g&group_seen:raise ValueError('nonindependent, partial or reused effect source groups')
        group_seen.update(g)
        pin=_sha(f.wire());eid=_sha(encode([key,pin,map_.digest]));gid=_sha(encode(sorted(g)))
        role=(packet.scope,packet.context,packet.time,o.predicate,o.from_role,o.identity,o.to_role)
        receipts.append(EffectReceipt(EffectPair(r.left_anchor,r.right_anchor,canonical),pin,f.pins,role,tuple(sorted(g)),tuple(sorted(set(p.pins)|set(q.pins))),tuple(sorted(set(p.roles)|set(q.roles))),eid))
        left.append(p.coordinate);right.append(q.coordinate);shares.append(np.eye(len(contexts))[contexts.index(packet.context)]);outcomes.append(float(interval[0]));highs.append(float(interval[1]));eids.append(eid);groups.append(gid)
    args=(np.asarray(left),np.asarray(right),np.asarray(shares),np.asarray(outcomes))
    rest=(tuple(eids),tuple(groups),map_.digest)
    batch=IntervalOutcomeBatch(*args,np.asarray(highs),*rest) if interval_bounds else EffectBatch(*args,*rest)
    return ObservationSet(batch,tuple(receipts),len(req),inspected,frozenset(anchors),frozenset(pairs),frozenset(group_seen))


def _independent(sets,strict):
    for i,a in enumerate(sets):
        for b in sets[:i]:
            if a.groups&b.groups or a.pairs&b.pairs or (strict and a.anchor_ids&b.anchor_ids):raise ValueError('leaked effect source groups, pairs or anchors across sets')


def _rmse(model,b):
    p=model.squared_distance(b.left,b.right,b.context,source_version=b.source_version)
    return float(np.sqrt(np.average((p-b.effect_squared)**2,weights=b.group_weights())))


@dataclass(frozen=True,eq=False)
class WitnessedMetricSession:
    """Exact local map + effect receipt binding; reusable but re-read each use.

    This is not a security sandbox: source owner must serialize reads/writes,
    and hold the session as issued, not invent new weights or frames. All
    public returned hypotheses remain non-executable.
    """
    body:KnowledgeBody
    atlas:Atlas
    transform:RigidMap
    contexts:tuple[str,...]
    predicate:str
    axis:str
    unit:str
    sets:tuple[ObservationSet,...]
    model:ContextMetric|OrientedMetric|ReservedOrientation
    method:str
    cal_rmse:tuple[tuple[str,float],...]
    setup_calls:int
    setup_inspected:int
    strict:bool=True
    execution_permitted:bool=field(default=False,init=False)

    @classmethod
    def fit(cls,body,atlas,transform,fit,cal,*,contexts,predicate,axis,unit,rank,seed=0,reserve=0,min_relative_gain=.02,strict=True):
        c,i=_qualify_map(body,atlas,transform);contexts=tuple(contexts)
        a=_observations(body,atlas,transform,contexts,fit,predicate=predicate,axis=axis,unit=unit)
        b=_observations(body,atlas,transform,contexts,cal,predicate=predicate,axis=axis,unit=unit)
        _independent((a,b),strict)
        width=a.batch.left.shape[1]
        if type(rank)is not int or not 1<=rank<width or type(reserve)is not int or reserve<0 or rank+reserve>=width or not np.isfinite(min_relative_gain) or not 0<=min_relative_gain<1:raise ValueError('bounded rank/capacity/CAL gate required')
        models=[]
        # Strong controls consume identical outcomes. Full per-coordinate
        # diagonal and scalar Euclidean often cost fewer bytes than orientation.
        for name,chart in [('isotropic',ProductChart((width,),(0.,))),('diagonal',ProductChart((1,)*width,(0.,)*width))]:
            try:
                m=ContextMetric.fit(chart,a.batch);models.append((name,m,_rmse(m,b.batch)))
            except (ValueError,RuntimeError,np.linalg.LinAlgError):pass
        for name in ('random','pca','effect'):
            try:
                m=OrientedMetric.fit(fit_basis(a.batch,rank,name,seed=seed),a.batch);models.append((name,m,_rmse(m,b.batch)))
            except (ValueError,RuntimeError,np.linalg.LinAlgError):pass
        controls=[m for m in models if m[0]!='effect']
        if not controls:raise ValueError('no qualified baseline')
        best=min(controls,key=lambda m:(m[2],m[1].numeric_nbytes,m[0]))
        effect=next((m for m in models if m[0]=='effect'),None)
        chosen=effect if effect is not None and effect[2]<(1-min_relative_gain)*best[2] else best
        model=chosen[1]
        if reserve and type(model)is OrientedMetric:
            model=ReservedOrientation.from_metric(model,a.batch,b.batch,reserve=reserve)
        return cls(body,atlas,transform,contexts,predicate,axis,unit,(a,b),model,chosen[0],tuple((m[0],m[2])for m in models),c+a.calls+b.calls,i+a.inspected+b.inspected,strict)

    def _fresh_effects(self):
        calls=inspected=0;ok=True
        for source in self.sets:
            for r in source.receipts:
                f=self.body.read(r.request.packet);calls+=1;inspected+=f.inspected
                if _sha(f.wire())!=r.frame_sha:ok=False
        return ok,calls,inspected

    def rank(self,anchors,queries,*,shares,region_filter=None,candidate_sets=None):
        qs=tuple(queries)
        if not qs or len(qs)>64 or len(set(qs))!=len(qs):raise ValueError('bounded unique target queries required')
        ok,c,i=self._fresh_effects()
        if not ok:return AtlasQueryBatch(tuple(AtlasQueryResult('stale_effect_evidence',map_digest=self.transform.digest)for _ in qs),c,i)
        batch=rank_atlas_batch(self.body,self.atlas,self.transform,anchors,qs,metric=self.model,shares=shares,region_filter=region_filter,candidate_sets=candidate_sets)
        pp={p for s in self.sets for r in s.receipts for p in r.pins+r.coordinate_pins};rr={role for s in self.sets for r in s.receipts for role in (r.roles,)+r.coordinate_roles};ee={r.evidence_id for s in self.sets for r in s.receipts}
        # Preserve *all* FIT/CAL/growth selection lineage, not merely selected weights.
        out=tuple(replace(r,candidates=tuple(replace(x,pins=tuple(sorted(set(x.pins)|pp)),roles=tuple(sorted(set(x.roles)|rr)),metric_evidence=tuple(sorted(set(x.metric_evidence)|ee)))for x in r.candidates))for r in batch.results)
        return AtlasQueryBatch(out,c+batch.hkb_calls,i+batch.hkb_inspected)

    def grow(self,anchor,fit,cal,*,seed=0,min_relative_gain=.02):
        if type(self.model)is not ReservedOrientation:raise ValueError('selected metric has no designated reserve')
        ok,c,i=self._fresh_effects()
        if not ok:raise ValueError('stale effect evidence')
        mc,mi=_qualify_map(self.body,self.atlas,self.transform)
        kwargs=dict(predicate=self.predicate,axis=self.axis,unit=self.unit)
        a=_observations(self.body,self.atlas,self.transform,self.contexts,fit,**kwargs);b=_observations(self.body,self.atlas,self.transform,self.contexts,cal,**kwargs)
        sets=self.sets+(a,b);_independent(sets,self.strict)
        d=self.model.grow_anchor(anchor,a.batch,b.batch,seed=seed,min_relative_gain=min_relative_gain)
        return d,replace(self,sets=sets,model=d.model,setup_calls=c+mc+a.calls+b.calls,setup_inspected=i+mi+a.inspected+b.inspected)
