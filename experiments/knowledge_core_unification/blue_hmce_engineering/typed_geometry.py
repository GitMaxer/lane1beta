"""Experimental, source-witnessed HMCE x UKC typed geometry (not a decoder).

Independent immutable identity anchor; witnessed A/B/role/context/path blocks;
train/cal qualified sparse cross-block maps; a bounded 64D native transport
and same-angle norm control.  No target-token/answer/role truth API, no
inference state mutation, and no claim that geometry is learned semantics.
"""
from __future__ import annotations
from dataclasses import dataclass, fields
from typing import Optional
import hashlib
import base64
import json
import math
import re
from collections import Counter
import numpy as np

NATIVE_DIM = 64
BLOCKS = ('identity', 'a', 'b', 'role', 'context', 'path')
VARIANTS = ('adaptive', 'fixed', 'dense', 'dense_matched', 'a_only', 'b_only', 'stock', 'sham')
MAX_FIELDS = 128
MAX_RAW = 8192
MAX_SOURCE_SPANS = 32


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def valid_name(value):
    return type(value) is str and 0 < len(value.encode('utf-8')) <= 256 and '\x00' not in value


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canon(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def vector_sha(v):
    return sha(np.asarray(v, dtype='<f4').tobytes())


def immutable(v):
    return np.frombuffer(np.asarray(v, dtype='<f4').tobytes(), dtype='<f4')


def unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v, dtype=np.float64)


def squash(v):
    n = float(np.linalg.norm(v))
    return v / max(n, 1.0)


def code(seed, domain, payload, width):
    """Deterministic local random code; no source_id, target or split input."""
    pre = canon(['HMCE-UKC.geometry.v1', int(seed), domain, payload])
    # SHA derived signed coordinates: fully deterministic across process/platform.
    raw = hashlib.shake_256(pre).digest(4*width)
    z = np.frombuffer(raw, dtype='<u4').astype(np.float64) / (2**32-1)
    return unit(2*z-1)


@dataclass(frozen=True)
class Span:
    start: int
    end: int

    def text(self, raw):
        require(type(self.start) is int and type(self.end) is int and 0 <= self.start < self.end <= len(raw),
                'invalid source byte span')
        try:
            return raw[self.start:self.end].decode('utf-8', 'strict')
        except UnicodeDecodeError as exc:
            raise ValueError('span splits UTF8 occurrence') from exc


@dataclass(frozen=True)
class AField:
    axis: str
    span: Span
    low: float
    high: float
    unit: str = '1'
    kind: str = 'number'

    def measured(self, raw):
        require(valid_name(self.axis) and valid_name(self.unit) and type(self.span) is Span and
                type(self.low) in (float,int) and type(self.high) in (float,int) and
                math.isfinite(self.low) and math.isfinite(self.high) and self.low < self.high,
                'invalid A field schema')
        literal = self.span.text(raw)
        require(self.kind in ('number', 'span_length', 'span_position', 'source_length'), 'unknown measurement kind')
        if self.kind == 'number':
            require(re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', literal) is not None,
                    'A requires actual numeric literal')
            value = float(literal)
        elif self.kind == 'span_length':
            value = float(self.span.end-self.span.start)
        elif self.kind == 'span_position':
            value = self.span.start/len(raw)
        else:
            value = float(len(raw))
        require(math.isfinite(value) and self.low <= value <= self.high, 'A value outside schema')
        return float(value), 2*(value-self.low)/(self.high-self.low)-1


@dataclass(frozen=True)
class BField:
    axis: str
    label: str
    present: bool
    span: Span

    def witnessed(self, raw):
        require(valid_name(self.axis) and valid_name(self.label) and type(self.present) is bool and type(self.span) is Span,
                'invalid B field')
        literal = self.span.text(raw)
        require(literal == self.label if self.present else literal in ('!'+self.label,'not '+self.label),
                'B claim must be a literal category or explicit witnessed absence')
        return literal


@dataclass(frozen=True)
class Observation:
    source_id: str
    revision: int
    raw: bytes
    identity: Span
    a: tuple[AField,...] = ()
    b: tuple[BField,...] = ()
    role: Optional[Span] = None
    context: tuple[Span,...] = ()
    path: tuple[Span,...] = ()

    def validate(self):
        require(valid_name(self.source_id) and type(self.revision) is int and 0 <= self.revision < 2**31 and
                type(self.raw) is bytes and 0 < len(self.raw) <= MAX_RAW and type(self.identity) is Span,
                'invalid observation/source header')
        try:
            self.raw.decode('utf-8', 'strict')
        except UnicodeDecodeError as exc:
            raise ValueError('invalid UTF8 source') from exc
        require(all(type(s) is tuple for s in (self.a,self.b,self.context,self.path)) and
                len(self.a)+len(self.b)+len(self.context)+len(self.path) <= MAX_FIELDS,
                'bounded immutable evidence lists required')
        require(len(self.path) <= MAX_SOURCE_SPANS and len(self.context) <= MAX_SOURCE_SPANS, 'source span cap')
        literal = self.identity.text(self.raw)
        require(valid_name(literal), 'invalid identity literal')
        a_schema = {}
        for f in self.a:
            require(type(f) is AField, 'typed A field required')
            f.measured(self.raw)
            key = (f.low,f.high,f.unit,f.kind)
            require(f.axis not in a_schema or a_schema[f.axis] == key, 'conflicting A schema')
            a_schema[f.axis] = key
        for f in self.b:
            require(type(f) is BField, 'typed B field required')
            f.witnessed(self.raw)
        for sp in ((self.role,) if self.role is not None else ())+self.context+self.path:
            require(type(sp) is Span and valid_name(sp.text(self.raw)), 'invalid contextual literal')
        require(all(a.end <= b.start for a,b in zip(self.path,self.path[1:])),
                'path must preserve non-overlapping chronological source spans')
        return literal

    def receipt_sha(self):
        # Sources are validated before receipt issuance; exact spans, measurements
        # and category claims are canonicalized in the receipt, never inferred.
        self.validate()
        sp = lambda p: None if p is None else [p.start,p.end]
        return sha(canon({'source_id':self.source_id,'revision':self.revision,'raw_sha':sha(self.raw),
                          'identity':sp(self.identity),'a':[[f.axis,sp(f.span),f.low,f.high,f.unit,f.kind]for f in self.a],
                          'b':[[f.axis,f.label,f.present,sp(f.span)]for f in self.b],'role':sp(self.role),
                          'context':[sp(x)for x in self.context],'path':[sp(x)for x in self.path]}))


@dataclass(frozen=True)
class Layout:
    identity: int = 20
    a: int = 10
    b: int = 10
    role: int = 8
    context: int = 8
    path: int = 8

    def __post_init__(self):
        require(all(type(getattr(self,n)) is int and getattr(self,n)>0 for n in BLOCKS) and
                sum(getattr(self,n)for n in BLOCKS)==NATIVE_DIM, 'positive block widths must sum to native 64D')

    def slices(self):
        out = {}
        off = 0
        for n in BLOCKS:
            out[n] = slice(off,off+getattr(self,n))
            off += getattr(self,n)
        return out


@dataclass(frozen=True)
class BlockReceipt:
    name: str
    start: int
    end: int
    observed_count: int
    norm: float
    sha: str
    predicted_norm: float
    active_edges: tuple[str,...]


@dataclass(frozen=True)
class GeometryReceipt:
    source_sha: str
    identity_sha: str
    identity_known: bool
    variant: str
    status: str
    typed_bytes: bytes
    vector_bytes: bytes
    blocks: tuple[BlockReceipt,...]
    angle: float
    norm: float
    digest: str
    model_sha: str
    property_states: tuple[tuple[str,str,str],...]

    @property
    def typed(self):
        """64D immutable typed anchor+blocks (not the transformed native query)."""
        return np.frombuffer(self.typed_bytes,dtype='<f4')

    @property
    def vector(self):
        """64D immutable delivered vector (native transport if supplied)."""
        return np.frombuffer(self.vector_bytes,dtype='<f4')

    def block(self, name):
        return next(b for b in self.blocks if b.name==name)


@dataclass
class _Row:
    obs: Observation
    split: str
    obs_sha: str
    vectors: dict
    counts: dict


class TypedAtlas64:
    """Bounded fit/cal source ledger and detached typed cross-block encoder.

    Only explicit observe(..., split=fit|cal) changes the evidence ledger.
    fit() qualifies a sparse model and calibrates controls.  encode() never
    changes source memory or maps.  Identity is exact witnessed bytes.
    """
    def __init__(self, seed=0, layout=None, max_edges_per_dest=2, bridge_strength=.25,
                 angle=.35, ridge=.1, min_fit_groups=8, min_cal_groups=4, min_cal_gain=.05,
                 max_sources=4096, max_coefficients=None, max_rows=16384, max_revisions=16384):
        require(type(seed)is int and 0<=seed<2**31,'seed')
        self.seed=seed
        self.layout=Layout()if layout is None else layout
        require(type(self.layout)is Layout,'exact Layout')
        require(type(max_edges_per_dest)is int and 0<=max_edges_per_dest<=len(BLOCKS)-1,'bounded sparse degree')
        require(type(max_sources)is int and 1<=max_sources<=65536 and type(max_rows)is int and 1<=max_rows<=262144 and
                type(max_revisions)is int and 1<=max_revisions<=262144,'bounded source ledger')
        require(type(bridge_strength)in(float,int) and 0<=bridge_strength<=.5 and
                type(angle)in(float,int) and 0<=angle<=math.pi/3 and
                type(ridge)in(float,int) and 0<ridge<=10 and
                type(min_cal_gain)in(float,int) and 0<=min_cal_gain<1,'invalid bridge/angle settings')
        require(type(min_fit_groups)is int and min_fit_groups>=2 and type(min_cal_groups)is int and min_cal_groups>=2,
                'insufficient independent group requirement')
        require(max_coefficients is None or type(max_coefficients)is int and 0<=max_coefficients<=NATIVE_DIM*NATIVE_DIM,
                'bounded bridge coefficient budget')
        self.max_edges_per_dest=max_edges_per_dest;self.bridge_strength=float(bridge_strength)
        self.angle=float(angle);self.ridge=float(ridge);self.min_fit_groups=min_fit_groups;self.min_cal_groups=min_cal_groups
        self.min_cal_gain=float(min_cal_gain);self.max_sources=max_sources
        self.max_coefficients=NATIVE_DIM*NATIVE_DIM if max_coefficients is None else max_coefficients
        self._slices=self.layout.slices()
        self._sources={};self._history=[];self._tombstone={};self._epoch=0
        self.max_rows=max_rows;self.max_revisions=max_revisions;self._schemas={}
        self._rows_count=0;self._fit_epoch=None;self._models={};self._bridges=[]
        self._known=set()
        self._model_sha=sha(canon({'state':'unfit','seed':seed,'layout':vars(self.layout)}))
        # Fixed seeded global residual permutation/signs, independent of source.
        g=np.random.default_rng(np.random.SeedSequence([seed,14791]))
        d=NATIVE_DIM-self.layout.identity
        self._sham_perm=g.permutation(d)
        self._sham_sign=np.where(g.random(d)<.5,-1.,1.)

    def _raw_blocks(self,obs):
        require(type(obs)is Observation,'exact Observation required')
        identity=obs.validate();v={n:np.zeros(getattr(self.layout,n),np.float64)for n in BLOCKS}
        counts={n:0 for n in BLOCKS};states=[]
        v['identity']=code(self.seed,'identity',[identity],self.layout.identity);counts['identity']=1
        amap={}
        for f in obs.a:
            val,z=f.measured(obs.raw)
            amap.setdefault((f.axis,f.unit,f.kind,f.low,f.high),set()).add((val,z))
        for key,vals in sorted(amap.items()):
            axis,unit_name,kind,lo,hi=key
            if len(vals)!=1:
                states.append(('A',axis,'conflict'))
                vv=code(self.seed,'A-conflict',list(key),self.layout.a)
            else:
                value,z=next(iter(vals));states.append(('A',axis,'observed'))
                # A presence channel differentiates known zero from unknown.
                vv=.45*code(self.seed,'A-present',list(key),self.layout.a)+.55*z*code(self.seed,'A-value',list(key),self.layout.a)
            v['a']+=vv;counts['a']+=1
        if counts['a']:v['a']=squash(v['a']/math.sqrt(counts['a']))
        bmap={}
        for f in obs.b:
            f.witnessed(obs.raw)
            bmap.setdefault((f.axis,f.label),set()).add(f.present)
        for key,values in sorted(bmap.items()):
            state='conflict'if len(values)>1 else 'observed'if True in values else 'explicit_absence'
            axis,label=key;states.append(('B',axis+':'+label,state))
            vv=code(self.seed,'B-'+state,list(key),self.layout.b)
            v['b']+=vv;counts['b']+=1
        if counts['b']:v['b']=squash(v['b']/math.sqrt(counts['b']))
        if obs.role is not None:
            v['role']=code(self.seed,'role-literal',[obs.role.text(obs.raw)],self.layout.role);counts['role']=1
        # Context treated as unordered attributes; path is expressly order-sensitive.
        ctx=sorted(set(sp.text(obs.raw)for sp in obs.context))
        for literal in ctx:v['context']+=code(self.seed,'context-literal',[literal],self.layout.context)
        counts['context']=len(ctx)
        if ctx:v['context']=squash(v['context']/math.sqrt(len(ctx)))
        for sp in obs.path:
            v['path']=.65*v['path']+code(self.seed,'path-literal',[sp.text(obs.raw)],self.layout.path)
        counts['path']=len(obs.path)
        if obs.path:v['path']=squash(v['path'])
        return identity,v,counts,tuple(states)

    def observe(self,obs,split='fit'):
        require(split in ('fit','cal'),'only FIT/CAL source admission (never held)')
        ident,v,counts,states=self._raw_blocks(obs)
        proposed_schemas=dict(self._schemas)
        for a in obs.a:
            schema=(a.low,a.high,a.unit,a.kind)
            require(a.axis not in proposed_schemas or proposed_schemas[a.axis]==schema,'A normalization/unit schema changed')
            proposed_schemas[a.axis]=schema
        obs_sha=obs.receipt_sha()
        old=self._sources.get(obs.source_id);tomb=self._tombstone.get(obs.source_id)
        require(tomb is None or obs.revision>tomb[0] and split==tomb[1],'stale revoked or cross-split source')
        if old is not None:
            rev,spl,raw_sha,rows=old
            require(spl==split and obs.revision>=rev,'stale or cross-split source')
            if obs.revision==rev:
                require(raw_sha==sha(obs.raw),'same revision source bytes changed')
                key=(obs.identity.start,obs.identity.end)
                if key in rows:
                    require(rows[key].obs_sha==obs_sha,'same revision identity observation changed')
                    return False
                require(len(rows)<MAX_SOURCE_SPANS and self._rows_count<self.max_rows,'too many identities in source or row cap')
                updated={**rows,key:_Row(obs,split,obs_sha,v,counts)}
                self._rows_count+=1
            else:
                require(len(self._history)<self.max_revisions,'revision cap')
                self._history.append((obs.source_id,rev,spl,raw_sha,tuple(sorted(r.obs_sha for r in rows.values()))))
                key=(obs.identity.start,obs.identity.end)
                updated={key:_Row(obs,split,obs_sha,v,counts)}
                self._rows_count+=1-len(rows)
        else:
            require(len(set(self._sources)|set(self._tombstone)|{obs.source_id})<=self.max_sources and self._rows_count<self.max_rows,'source/row cap')
            key=(obs.identity.start,obs.identity.end)
            updated={key:_Row(obs,split,obs_sha,v,counts)}
            self._rows_count+=1
        self._sources[obs.source_id]=(obs.revision,split,sha(obs.raw),updated)
        self._epoch+=1;self._schemas=proposed_schemas
        if old is not None and obs.revision>old[0]:
            self._known={r.obs.identity.text(r.obs.raw)for _,_,_,rs in self._sources.values()for r in rs.values()}
        else:self._known.add(ident)
        return True

    def revoke(self,source_id,expected_revision):
        require(source_id in self._sources,'unknown source')
        rev,spl,raw_sha,rows=self._sources[source_id]
        require(type(expected_revision)is int and expected_revision==rev,'revision mismatch')
        require(len(self._history)<self.max_revisions,'revision cap')
        self._history.append((source_id,rev,spl,raw_sha,tuple(sorted(r.obs_sha for r in rows.values()))))
        self._tombstone[source_id]=(rev,spl);del self._sources[source_id]
        self._rows_count-=len(rows);self._epoch+=1
        self._known={r.obs.identity.text(r.obs.raw)for _,_,_,rs in self._sources.values()for r in rs.values()}

    def _dataset(self,split,srcs,dst,require_sources):
        group_rows=[]
        for sid,(rev,spl,raw_sha,rows)in sorted(self._sources.items()):
            if spl!=split:continue
            local=[]
            for key,r in sorted(rows.items()):
                if not r.counts[dst]:continue
                if require_sources and not all(r.counts[s]for s in srcs):continue
                xx=np.concatenate([r.vectors[n]for n in srcs])
                if not np.any(xx):continue
                local.append((xx,r.vectors[dst]))
            if local:
                n=len(local)
                group_rows.extend((x,y,1.0/n,sid)for x,y in local)
        dim=sum(getattr(self.layout,n)for n in srcs);outdim=getattr(self.layout,dst)
        if not group_rows:
            return np.zeros((0,dim)),np.zeros((0,outdim)),np.zeros(0),0
        return (np.stack([r[0]for r in group_rows]),np.stack([r[1]for r in group_rows]),
                np.array([r[2]for r in group_rows]),len(set(r[3]for r in group_rows)))

    def _ridge(self,x,y,w):
        xx=x*np.sqrt(w[:,None]);yy=y*np.sqrt(w[:,None])
        return np.linalg.solve(xx.T@xx+self.ridge*np.eye(x.shape[1]),xx.T@yy)

    @staticmethod
    def _gain(x,y,w,W):
        pred=x@W
        denominator=float(np.sum(w[:,None]*y**2));num=float(np.sum(w[:,None]*(y-pred)**2))
        return 0. if denominator<=1e-12 else 1-num/denominator

    def _fit_map(self,srcs,dst,require_sources):
        X,Y,w,nf=self._dataset('fit',srcs,dst,require_sources)
        u,v,wc,nc=self._dataset('cal',srcs,dst,require_sources)
        item={'sources':tuple(srcs),'dest':dst,'fit_rows':len(X),'cal_rows':len(u),'fit_groups':nf,'cal_groups':nc}
        if nf<self.min_fit_groups or nc<self.min_cal_groups:
            return dict(item,fit_gain=None,cal_gain=None,qualified=False,reason='insufficient_independent_groups'),None
        W=self._ridge(X,Y,w)
        fg=self._gain(X,Y,w,W);cg=self._gain(u,v,wc,W)
        ok=fg>0 and cg>=self.min_cal_gain
        return dict(item,fit_gain=float(fg),cal_gain=float(cg),qualified=bool(ok),
                    reason='qualified'if ok else 'no_calibration_support'),W

    def fit(self):
        """Fit train-only least-squares maps; independent calibration qualifies."""
        self._bridges=[];self._models={'adaptive':{},'dense':{},'dense_matched':{}}
        candidates={}
        stats=[]
        # Train and calibrate each directed cross-factor bridge, never to identity.
        for dst in BLOCKS[1:]:
            for src in BLOCKS:
                if src==dst:continue
                r,W=self._fit_map((src,),dst,True)
                r.update(kind='sparse_edge',parameter_count=getattr(self.layout,src)*getattr(self.layout,dst),active=False)
                stats.append(r)
                if r['qualified']:candidates[(src,dst)]=(r,W)
        # Descending training evidence gain; CAL is an admission threshold only.
        selected=[];spent=0;degrees=Counter()
        for (src,dst),(r,W) in sorted(candidates.items(),key=lambda z:(-z[1][0]['fit_gain'],z[0])):
            cost=r['parameter_count']
            if degrees[dst]>=self.max_edges_per_dest or spent+cost>self.max_coefficients:continue
            selected.append((src,dst,r,W));degrees[dst]+=1;spent+=cost;r['active']=True
        for src,dst,r,W in selected:
            self._models['adaptive'].setdefault(dst,[]).append(((src,),W.copy(),r))
        # Dense full has its own independent qualification; dense-matched
        # factorizes every input/output map to fit no more coefficients than
        # the selected sparse candidate at that destination.
        for dst in BLOCKS[1:]:
            srcs=tuple(s for s in BLOCKS if s!=dst)
            r,W=self._fit_map(srcs,dst,False)
            r.update(kind='dense_full',parameter_count=(NATIVE_DIM-getattr(self.layout,dst))*getattr(self.layout,dst),active=bool(r['qualified']))
            stats.append(r)
            if W is None:continue
            if r['qualified']:self._models['dense'][dst]=[(srcs,W.copy(),r)]
            cap=sum(rec['parameter_count']for src,d,rec,mat in selected if d==dst)
            dims=W.shape;rank=min(min(dims),cap//sum(dims))
            mm=dict(r);mm.update(kind='dense_matched',active=False,rank=int(rank),parameter_count=int(rank*sum(dims)),
                               sparse_budget=int(cap),qualified=False)
            if rank>0:
                u,ss,vh=np.linalg.svd(W,full_matrices=False)
                left=u[:,:rank]*np.sqrt(ss[:rank]);right=np.sqrt(ss[:rank,None])*vh[:rank,:]
                Z=left@right
                X,Y,w,nf=self._dataset('fit',srcs,dst,False);calx,caly,calw,nc=self._dataset('cal',srcs,dst,False)
                fg=self._gain(X,Y,w,Z);cg=self._gain(calx,caly,calw,Z)
                ok=fg>0 and cg>=self.min_cal_gain
                mm.update(fit_gain=float(fg),cal_gain=float(cg),qualified=bool(ok),active=bool(ok),reason='qualified'if ok else'no_calibration_support')
                if ok:self._models['dense_matched'][dst]=[(srcs,(left.copy(),right.copy()),mm)]
            else:mm.update(reason='zero_matched_rank',fit_gain=None,cal_gain=None)
            stats.append(mm)
        self._bridges=stats
        self._fit_epoch=self._epoch
        self._known={r.obs.identity.text(r.obs.raw)for _,_,_,rs in self._sources.values()for r in rs.values()}
        maps=[]
        for mode,ds in sorted(self._models.items()):
            for dst,items in sorted(ds.items()):
                for srcs,W,r in items:
                    mats=(W,)if isinstance(W,np.ndarray)else W
                    maps.append([mode,dst,srcs,[sha(np.asarray(m,dtype='<f8').tobytes())for m in mats]])
        sources=tuple(sorted((sid,rev,spl,raw_sha,tuple(sorted(r.obs_sha for r in rs.values())))for sid,(rev,spl,raw_sha,rs)in self._sources.items()))
        self._model_sha=sha(canon({'seed':self.seed,'layout':vars(self.layout),'maps':maps,'sources':sources,
                                   'epoch':self._epoch,'ridge':self.ridge,'gain':self.min_cal_gain,
                                   'max_coefficients':self.max_coefficients,'max_edges':self.max_edges_per_dest}))
        return self.summary()

    def summary(self):
        parameters={'fixed':0,'stock':0,'a_only':0,'b_only':0}
        for mode,ds in self._models.items():parameters[mode]=sum(r['parameter_count']for items in ds.values()for srcs,W,r in items)
        for n in ('adaptive','dense','dense_matched'):parameters.setdefault(n,0)
        parameters['sham']=parameters['adaptive']
        num_rows={s:sum(len(rs)for _,spl,_,rs in self._sources.values()if spl==s)for s in ('fit','cal')}
        num_groups={s:sum(1 for _,spl,_,_ in self._sources.values()if spl==s)for s in ('fit','cal')}
        return dict(epoch=self._epoch,fit_epoch=self._fit_epoch,fitted=self._fit_epoch==self._epoch,
                    fit_sources=num_groups['fit'],cal_sources=num_groups['cal'],fit_rows=num_rows['fit'],cal_rows=num_rows['cal'],
                    layout=vars(self.layout).copy(),parameters=parameters,max_coefficients=self.max_coefficients,
                    bridges=[dict(r)for r in self._bridges],model_sha=self._model_sha,active_source_count=len(self._sources),
                    revisions_recorded=len(self._history),revoked_sources=len(self._tombstone),
                    native_dim=NATIVE_DIM,unknown_imputed_as_observation=False,fit_cal_source_disjoint=True)

    def bridge_snapshot(self):
        """Export exact map bytes with fit/cal source receipt provenance.

        This is a detached, readonly audit snapshot, not an authority imported
        from another process. A qualified policy must reconstruct its maps
        from the acknowledged fit/cal evidence before use.
        """
        require(self._fit_epoch==self._epoch,'bridge model not fit/current')
        maps=[]
        for mode,ds in sorted(self._models.items()):
            for dest,items in sorted(ds.items()):
                for srcs,W,r in items:
                    mats=(W,)if isinstance(W,np.ndarray)else W
                    ms=[]
                    for m in mats:
                        b=np.asarray(m,dtype='<f8').tobytes()
                        ms.append(dict(shape=list(m.shape),dtype='<f8',sha256=sha(b),b64=base64.b64encode(b).decode('ascii')))
                    maps.append(dict(variant=mode,destination=dest,sources=list(srcs),matrices=ms,qualification=dict(r)))
        receipt=dict(model_sha=self._model_sha,epoch=self._epoch,layout=vars(self.layout).copy(),maps=maps,
                     sources=[dict(source_id=sid,revision=rev,split=spl,raw_sha=raw_sha,
                                   observation_sha=sorted(r.obs_sha for r in rows.values()))
                              for sid,(rev,spl,raw_sha,rows)in sorted(self._sources.items())],
                     execution_permitted=False)
        return dict(receipt,sha256=sha(canon(receipt)))

    def verify_bridge_snapshot(self,snapshot):
        require(type(snapshot)is dict and self._fit_epoch==self._epoch,'current detached bridge snapshot required')
        return snapshot==self.bridge_snapshot()

    def _typed(self,obs,variant):
        ident,v,counts,states=self._raw_blocks(obs)
        for a in obs.a:
            schema=(a.low,a.high,a.unit,a.kind)
            require(a.axis not in self._schemas or self._schemas[a.axis]==schema,'A normalization/unit schema changed')
        mode='adaptive'if variant=='sham'else variant
        if mode in ('adaptive','dense','dense_matched'):
            require(self._fit_epoch==self._epoch,'bridge model not fit/current; fit() required')
        if mode=='stock':
            for n in BLOCKS[1:]:v[n]=np.zeros_like(v[n]);counts[n]=0
        elif mode in ('a_only','b_only'):
            chosen='a'if mode=='a_only'else'b'
            for n in BLOCKS[1:]:
                if n!=chosen:v[n]=np.zeros_like(v[n]);counts[n]=0
        out={n:x.copy()for n,x in v.items()}
        predictions={n:0. for n in BLOCKS};active={n:()for n in BLOCKS}
        if mode in self._models:
            for dst,items in self._models[mode].items():
                require(dst!='identity','bridges must never overwrite identity')
                # A prediction is not a witnessed claim. Missing target remains
                # unknown; no cross-edge creates an observation or source fact.
                if not counts[dst]or np.linalg.norm(v[dst])<=1e-12:continue
                pp=[];edges=[]
                for srcs,W,r in items:
                    if mode=='adaptive' and not all(counts[s]for s in srcs):continue
                    x=np.concatenate([v[s]for s in srcs])
                    pred=x@W if isinstance(W,np.ndarray)else (x@W[0])@W[1]
                    pp.append(pred);edges.extend(srcs)
                if pp:
                    p=np.mean(pp,axis=0);n=float(np.linalg.norm(p));bound=self.bridge_strength*float(np.linalg.norm(v[dst]))
                    p=p*min(1.,bound/max(n,1e-12));out[dst]=squash(v[dst]+p)
                    predictions[dst]=float(np.linalg.norm(p));active[dst]=tuple(sorted(set(edges)))
        typed=np.concatenate([out[n]for n in BLOCKS])
        if variant=='sham':
            k=self.layout.identity;typed[k:]=typed[k:][self._sham_perm]*self._sham_sign
        # Identity kept exact in all variants, including sham.
        require(np.array_equal(typed[:self.layout.identity],v['identity']),'identity anchor mutation')
        # After sham transport block boundaries remain diagnostics of shuffled
        # vector, but semantic block interpretation applies to source-adaptive mode only.
        blocks=[]
        for n in BLOCKS:
            sl=self._slices[n];x=typed[sl]
            blocks.append(BlockReceipt(n,sl.start,sl.stop,counts[n],float(np.linalg.norm(x)),vector_sha(x),predictions[n],active[n]))
        return ident,typed,tuple(blocks),states

    def _transport(self,base,typed,variant,unshammed=None):
        x=np.asarray(base)
        require(x.shape==(NATIVE_DIM,) and x.dtype==np.dtype('float32') and np.isfinite(x).all(),'finite float native 64D query required')
        norm=float(np.linalg.norm(x.astype(np.float64)))
        if norm<=1e-12 or variant=='stock' or self.angle==0.:
            return x.astype(np.float32,copy=True),0.,'base_zero'if norm<=1e-12 else 'stock_or_zero_angle'
        q=x.astype(np.float64)/norm
        t=typed.copy();t[:self.layout.identity]=0.
        # The candidate/sham comparison must share applicability, not just
        # angle. Use unshammed adaptive tangent to decide when sham abstains.
        if unshammed is not None:
            u=unshammed.copy();u[:self.layout.identity]=0.
            p=u-float(q@u)*q
            if np.linalg.norm(p)<=1e-10:return x.astype(np.float32,copy=True),0.,'no_typed_tangent'
        tangent=t-float(q@t)*q
        if np.linalg.norm(tangent)<=1e-10:
            if variant!='sham':return x.astype(np.float32,copy=True),0.,'no_typed_tangent'
            # Rare rotated tangent degeneracy uses deterministic coordinate
            # orthogonal to the base. Explicit status records control fallback.
            basis=np.zeros(NATIVE_DIM);basis[int(np.argmin(np.abs(q)))]=1.
            tangent=basis-float(q@basis)*q;status='sham_tangent_fallback'
        else:status='transported'
        y=norm*(math.cos(self.angle)*q+math.sin(self.angle)*unit(tangent))
        y=y.astype(np.float32)
        yy=y.astype(np.float64);actual=math.acos(float(np.clip((q@yy)/np.linalg.norm(yy),-1.,1.)))
        require(abs(np.linalg.norm(yy)-norm)<=1e-6*max(1.,norm),'norm transport drift')
        require(abs(actual-self.angle)<=1e-6,'angle transport drift')
        return y,actual,status

    def encode(self,obs,base_query=None,variant='adaptive'):
        require(variant in VARIANTS,'unknown geometry variant')
        ident,typed,blocks,states=self._typed(obs,variant)
        candidate=None
        if variant=='sham' and base_query is not None:
            _,candidate,_,_=self._typed(obs,'adaptive')
        if base_query is None:
            vec=typed.astype(np.float32);theta=0.;status='detached_typed'
        else:vec,theta,status=self._transport(base_query,typed,variant,candidate)
        tb=np.asarray(typed,dtype='<f4').tobytes();vb=np.asarray(vec,dtype='<f4').tobytes()
        source_sha=obs.receipt_sha();identity_sha=sha(canon(['identity_literal',ident]));known=ident in self._known
        d=sha(canon({'source':source_sha,'identity':identity_sha,'variant':variant,'status':status,
                     'typed_sha':sha(tb),'vector_sha':sha(vb),'model':self._model_sha,'known':known}))
        return GeometryReceipt(source_sha,identity_sha,known,variant,status,tb,vb,blocks,float(theta),
                               float(np.linalg.norm(np.asarray(vec,dtype=np.float64))),d,self._model_sha,states)
