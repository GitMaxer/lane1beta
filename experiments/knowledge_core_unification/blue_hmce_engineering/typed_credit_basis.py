"""Experimental V3 physical-read factor basis (detached, no runtime hooks).

Matched pairs must differ in exactly one source-witnessed factor; independent
FIT/CAL source groups qualify a factor residual against equally ranked random
direction sham and unrelated-factor capture. Route marks source evidence,
never target/answer IDs. No tensor/W mutation is performed by this module.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import hashlib, json, math
import numpy as np
from typed_geometry import Span, valid_name, canon, sha, require

MAX_READ_DIM=4096
MAX_WITNESSES=8192


def unit(x):
    n=float(np.linalg.norm(x))
    return x/n if n>1e-12 else np.zeros_like(x)

def cap_norm(x,max_norm):
    n=float(np.linalg.norm(x))
    return x*min(1.,max_norm/max(n,1e-12))

def basis(X,rank):
    if X.size==0:return np.zeros((X.shape[1],0),np.float64),[]
    _,sv,V=np.linalg.svd(X,full_matrices=False)
    threshold=max(1e-10,float(sv[0])*1e-6)if len(sv)else 1e-10
    k=min(rank,int(np.sum(sv>threshold)))
    return V[:k].T.copy(),sv.tolist()

def null(X,Q):
    return X-(X@Q)@Q.T

def immutable(v):
    return np.frombuffer(np.asarray(v,dtype='<f4').tobytes(),dtype='<f4')

def arrsha(v):
    return sha(np.asarray(v,dtype='<f8').tobytes())

@dataclass(frozen=True)
class LiteralFactor:
    name:str
    spans:tuple[Span,...]
    transform:str='ordered'

    def value(self,raw):
        require(valid_name(self.name)and type(self.spans)is tuple and 0<len(self.spans)<=64 and
                self.transform in ('ordered','unordered','rank_order','masked'),'invalid literal factor')
        require(all(type(s)is Span for s in self.spans),'factor exact source spans')
        vals=tuple(s.text(raw)for s in self.spans)
        require(len(set((s.start,s.end)for s in self.spans))==len(self.spans),'duplicate factor spans')
        if self.transform=='ordered':return tuple(vals)
        if self.transform=='unordered':return tuple(sorted(vals))
        if self.transform=='rank_order':
            # Distinct literal ordering pattern, not absolute identities.
            # Ambiguous equal identities do not get an invented role.
            require(len(set(vals))==len(vals),'equal literal rank-order ambiguous')
            ordered=sorted(vals);return tuple(ordered.index(x)for x in vals)
        sorted_spans=sorted(self.spans,key=lambda s:s.start)
        require(all(a.end<=b.start for a,b in zip(sorted_spans,sorted_spans[1:])),'masked overlaps')
        out=[];off=0
        for s in sorted_spans:
            out.extend((raw[off:s.start].decode('utf-8'),'<span>'));off=s.end
        out.append(raw[off:].decode('utf-8'))
        return tuple(out)


@dataclass(frozen=True)
class NativeReadWitness:
    source_id:str
    revision:int
    raw:bytes
    position:int
    split:str
    factors:tuple[LiteralFactor,...]
    group_axis:str
    read_bytes:bytes
    read_sha:str
    eventful:bool
    evidence_class:str
    source_reference:str

    @classmethod
    def from_array(cls,source_id,revision,raw,position,split,factors,group_axis,read,eventful,
                   evidence_class='synthetic',source_reference='synthetic analytical control'):
        x=np.asarray(read)
        require(x.ndim==1 and x.dtype.kind=='f'and 1<=len(x)<=MAX_READ_DIM and np.isfinite(x).all(),
                'finite read dimensions')
        b=np.asarray(x,dtype='<f4').tobytes()
        return cls(source_id,revision,raw,position,split,factors,group_axis,b,sha(b),
                   eventful,evidence_class,source_reference)

    @property
    def read(self): return np.frombuffer(self.read_bytes,dtype='<f4')

    def validate(self):
        require(valid_name(self.source_id)and type(self.revision)is int and 0<=self.revision<2**31 and
                type(self.raw)is bytes and 0<len(self.raw)<=65536 and type(self.position)is int and
                0<=self.position<=32 and self.split in ('fit','cal','heldout') and
                type(self.factors)is tuple and 1<len(self.factors)<=16 and
                all(type(s)is LiteralFactor for s in self.factors)and len({s.name for s in self.factors})==len(self.factors)
                and type(self.eventful)is bool and self.evidence_class in ('synthetic','archived_native') and
                valid_name(self.source_reference),'invalid read provenance')
        self.raw.decode('utf-8','strict')
        require(type(self.read_bytes)is bytes and len(self.read_bytes)%4==0 and 1<=len(self.read_bytes)//4<=MAX_READ_DIM
                and sha(self.read_bytes)==self.read_sha and np.isfinite(self.read).all(),'read bytes/hash invalid')
        if self.eventful:require(float(np.linalg.norm(self.read.astype(np.float64)))>1e-12,'eventful read zero')
        values={s.name:s.value(self.raw)for s in self.factors}
        require(self.group_axis in values,'independent group axis missing')
        return values

    def receipt_sha(self):
        values=self.validate()
        return sha(canon({'source_id':self.source_id,'revision':self.revision,'raw_sha':sha(self.raw),
                          'position':self.position,'split':self.split,'factors':values,'group_axis':self.group_axis,
                          'read_sha':self.read_sha,'eventful':self.eventful,'evidence':self.evidence_class,
                          'source_reference':self.source_reference}))


@dataclass(frozen=True)
class Pair:
    first:NativeReadWitness
    second:NativeReadWitness
    factor:str
    group:tuple[str,...]

    def contrast(self):
        return self.second.read.astype(np.float64)-self.first.read.astype(np.float64)


@dataclass
class _Fit:
    factor:str
    q:np.ndarray
    nuisance:np.ndarray
    sham:np.ndarray
    qualified:bool
    metrics:dict


@dataclass(frozen=True)
class CreditReceipt:
    direction_bytes:bytes
    original_read_sha:str
    new_read_sha:str
    factor:str
    mode:str
    status:str
    original_norm:float
    actual_norm:float
    candidate_norm:float
    nuisance_norm:float
    active_projection_norm:float
    margin_cap:float
    protected_margin_before:float|None
    protected_margin_after_detached:float|None
    matched_norm_before_guard:bool
    evidence_sha:str
    factor_value_known:bool

    @property
    def direction(self):return np.frombuffer(self.direction_bytes,dtype='<f4')


def radial_margin_guard(W,direction,error,gain,X,targets,floor,tolerance=2e-5):
    """Pure FP64 full-vocab bound on a hypothetical local rank-one W write.

    Old targets are training labels for the separate protection ablation, not
    routed factor labels. Returns cap and minimum margin surplus pre/proposed
    detached; no W mutation, not native rounded-writer qualification.
    """
    W=np.asarray(W,dtype=np.float64);y=np.asarray(direction,dtype=np.float64)
    e=np.asarray(error,dtype=np.float64);X=np.asarray(X,dtype=np.float64)
    t=np.asarray(targets);f=np.asarray(floor,dtype=np.float64)
    require(W.ndim==2 and y.shape==(W.shape[0],)and e.shape==(W.shape[1],)and
            X.ndim==2 and X.shape[1]==W.shape[0]and t.shape==(len(X),)and t.dtype.kind in'iu'and
            f.shape==(len(X),W.shape[1])and np.all(t>=0)and np.all(t<W.shape[1])and
            all(np.isfinite(v).all()for v in (W,y,e,X,f)) and type(gain)in(float,int) and math.isfinite(gain)and
            0<=gain<=.25 and np.all(f>=0),'invalid static guard')
    scores=X@W;rows=np.arange(len(t));surplus=scores[rows,t,None]-scores-f
    before=float(np.min(surplus));require(before>=-tolerance,'old margin reserve already violated')
    drift=float(gain)*(X@y)[:,None]*(e[t,None]-e[None,:]);mask=drift < -1e-14
    cap=min(1.,.98*float(np.min(np.maximum(surplus[mask],0.)/(-drift[mask]))))if mask.any()else 1.
    after=float(np.min(surplus+cap*drift));require(after>=-tolerance,'detached margin cap violated')
    return float(cap),before,after


class TypedCreditBasis:
    def __init__(self, *, seed=0, max_rank=8, nuisance_rank=16, min_pairs=2,
                 min_groups=2,min_fit_residual=.08,min_cal_capture=.25,
                 min_cal_advantage=.10,max_cal_unrelated=.35,blend=.5,allow_unknown_factor_values=False):
        require(type(seed)is int and 0<=seed<2**31,'seed')
        require(type(max_rank)is int and 1<=max_rank<=32 and type(nuisance_rank)is int and 0<=nuisance_rank<=64,
                'bounded basis ranks')
        require(type(min_pairs)is int and min_pairs>=2 and type(min_groups)is int and min_groups>=2,'independent support')
        require(all(type(x)in(float,int)and 0<=x<=1 for x in
                    (min_fit_residual,min_cal_capture,min_cal_advantage,max_cal_unrelated,blend)),
                'bounded qualification/mixture')
        self.seed=seed;self.max_rank=max_rank;self.nuisance_rank=nuisance_rank
        self.min_pairs=min_pairs;self.min_groups=min_groups
        self.min_fit_residual=float(min_fit_residual);self.min_cal_capture=float(min_cal_capture)
        self.min_cal_advantage=float(min_cal_advantage);self.max_cal_unrelated=float(max_cal_unrelated);self.blend=float(blend)
        require(type(allow_unknown_factor_values)is bool,'unknown factor value policy');self.allow_unknown_factor_values=allow_unknown_factor_values
        self._rows=[];self._values={};self._keys=set();self._groups={};self._fit={};self._dim=None
        self._evidence=None;self._frozen=False;self._fit_sha=None;self._group_axis=None;self._factor_schema={};self._fit_values=defaultdict(set)

    def observe(self,w):
        require(not self._frozen,'frozen basis; new prospective fit required')
        require(type(w)is NativeReadWitness and w.split in ('fit','cal'),'only FIT/CAL source evidence')
        values=w.validate();dim=len(w.read)
        require(self._dim is None or self._dim==dim,'mixed read dimensions')
        require(self._evidence is None or self._evidence==w.evidence_class,'do not mix actual/synthetic evidence')
        require(self._group_axis is None or self._group_axis==w.group_axis,'independent group axis changed')
        schemas=dict(self._factor_schema)
        for f in w.factors:
            require(f.name not in schemas or schemas[f.name]==f.transform,'literal factor transform schema changed')
            schemas[f.name]=f.transform
        require(not any(r.source_id==w.source_id and r.position==w.position for r in self._rows),'one active source revision per position')
        key=(w.source_id,w.revision,w.position)
        require(key not in self._keys and len(self._rows)<MAX_WITNESSES,'duplicate/bounded physical witness')
        group=sha(canon(values[w.group_axis]));old=self._groups.get(group)
        require(old is None or old==w.split,'independent source group split leakage')
        # Same source ID must never cross split even if group metadata differs.
        require(not any(r.source_id==w.source_id and r.split!=w.split for r in self._rows),'source split leakage')
        self._dim=dim;self._evidence=w.evidence_class;self._group_axis=w.group_axis;self._factor_schema=schemas
        self._keys.add(key);self._groups[group]=w.split
        if w.split=='fit':
            for k,v in values.items():self._fit_values[k].add(sha(canon(v)))
        self._rows.append(w);self._values[w.receipt_sha()]=values

    def _pairs(self,split,factor):
        rows=[r for r in self._rows if r.split==split]
        values=[self._values[r.receipt_sha()]for r in rows]
        candidates=[];confounded=0;aliases=0;unavailable=0
        for i,a in enumerate(rows):
            av=values[i]
            if factor not in av:continue
            for j in range(i+1,len(rows)):
                b=rows[j];bv=values[j]
                if a.position!=b.position or a.source_id==b.source_id or set(av)!=set(bv)or av[factor]==bv[factor]:continue
                differing=[k for k in av if av[k]!=bv[k]]
                if differing!=[factor] and set(differing)!={factor}:
                    confounded+=1;continue
                if not a.eventful or not b.eventful:
                    unavailable+=1;continue
                g=tuple(sorted({sha(canon(av[a.group_axis])),sha(canon(bv[b.group_axis]))}))
                p=Pair(a,b,factor,g)
                candidates.append(p)
        # Pair reuse inflates evidence; select deterministic disjoint source
        # witnesses (separate source IDs at same observed position).
        selected=[];used=set()
        for p in sorted(candidates,key=lambda x:(x.group,x.first.source_id,x.second.source_id,x.first.position)):
            a=p.first.source_id; b=p.second.source_id
            if a in used or b in used: continue
            used.update((a,b));selected.append(p)
            if np.linalg.norm(p.contrast())<=1e-12:aliases+=1
        return selected,dict(candidate_pairs=len(candidates),disjoint_pairs=len(selected),aliases=aliases,
                             unavailable_pairs=unavailable,confounded_comparisons=confounded)

    @staticmethod
    def _matrix(pairs,dim):
        if not pairs:return np.zeros((0,dim)),[]
        D=np.stack([p.contrast()for p in pairs]);norm=np.linalg.norm(D,axis=1)
        return D/np.maximum(norm[:,None],1e-12),norm.tolist()

    @staticmethod
    def _capture(D,Q):
        if len(D)==0:return None
        return float(np.mean(np.sum((D@Q)**2,axis=1)))

    def fit(self):
        require(not self._frozen and self._rows,'nonempty prospective basis fit')
        dims=self._dim
        names=sorted({n.name for w in self._rows for n in w.factors})
        rows={}
        for factor in names:
            fp,fs=self._pairs('fit',factor);cp,cs=self._pairs('cal',factor)
            DF,fn=self._matrix(fp,dims);DC,cn=self._matrix(cp,dims)
            rows[factor]=(fp,fs,cp,cs,DF,DC,fn,cn)
        for factor in names:
            fp,fs,cp,cs,DF,DC,fn,cn=rows[factor]
            # Other single-factor evidence supplies nuisance span. This is
            # not a general old W margin guarantee; carry old TRAIN guard
            # separately when actual update writer runs.
            other_fit=[rows[g][4]for g in names if g!=factor and len(rows[g][4])]
            other_cal=[rows[g][5]for g in names if g!=factor and len(rows[g][5])]
            NF=np.concatenate(other_fit,axis=0)if other_fit else np.zeros((0,dims))
            NC=np.concatenate(other_cal,axis=0)if other_cal else np.zeros((0,dims))
            nuisance,ns=basis(NF,self.nuisance_rank)
            residual=null(DF,nuisance)
            Q,sv=basis(residual,self.max_rank)
            rank=Q.shape[1]
            # Random direction sham of exact same rank in nuisance-null.
            g=np.random.default_rng(np.random.SeedSequence([self.seed,int.from_bytes(hashlib.sha256(factor.encode()).digest()[:4],'little')]))
            sham,_=basis(null(g.normal(size=(rank*2+2,dims)),nuisance),rank)if rank else(np.zeros((dims,0)),[])
            fgroups=set(x for pair in fp for x in pair.group);cgroups=set(x for pair in cp for x in pair.group)
            residual_energy=float(np.mean(np.sum(residual**2,axis=1)))if len(residual)else 0.
            cal_capture=self._capture(DC,Q);sham_capture=self._capture(DC,sham)
            unrelated=self._capture(NC,Q)
            reasons=[]
            if len(fp)<self.min_pairs or len(cp)<self.min_pairs:reasons.append('insufficient_matched_pairs')
            if len(fgroups)<self.min_groups or len(cgroups)<self.min_groups:reasons.append('insufficient_independent_groups')
            if fgroups&cgroups:reasons.append('group_overlap')
            if rank==0 or residual_energy<self.min_fit_residual:reasons.append('confounded_or_aliased_residual')
            if sham.shape[1]!=rank:reasons.append('unmatched_direction_sham_rank')
            if cal_capture is None or sham_capture is None or cal_capture<self.min_cal_capture or cal_capture-sham_capture<self.min_cal_advantage:
                reasons.append('no_independent_calibration_advantage')
            if unrelated is not None and unrelated>self.max_cal_unrelated:reasons.append('unrelated_factor_capture')
            if not len(NC):reasons.append('no_unrelated_calibration_control')
            qualified=not reasons
            metrics=dict(factor=factor,rank=int(rank),nuisance_rank=int(nuisance.shape[1]),sham_rank=int(sham.shape[1]),
                         fit_groups=len(fgroups),cal_groups=len(cgroups),fit=fs,cal=cs,
                         residual_energy=residual_energy,cal_capture=cal_capture,sham_capture=sham_capture,
                         cal_unrelated_capture=unrelated,fit_pair_norms=fn,cal_pair_norms=cn,
                         fit_pair_sha=[[p.first.receipt_sha(),p.second.receipt_sha()]for p in fp],
                         cal_pair_sha=[[p.first.receipt_sha(),p.second.receipt_sha()]for p in cp],
                         q_sha=arrsha(Q),nuisance_sha=arrsha(nuisance),sham_sha=arrsha(sham),
                         qualified=qualified,reasons=reasons)
            self._fit[factor]=_Fit(factor,Q,nuisance,sham,qualified,metrics)
        self._fit_sha=sha(canon({'source_receipts':sorted(w.receipt_sha()for w in self._rows),
                                  'factor_metrics':{k:v.metrics for k,v in sorted(self._fit.items())},
                                  'geometry':'typed_credit_basis_v1','seed':self.seed,'evidence':self._evidence}))
        self._frozen=True;return self.summary()

    def summary(self):
        return dict(frozen=self._frozen,evidence=self._evidence,read_dim=self._dim,fit_sha=self._fit_sha,
                    fit_witnesses=sum(w.split=='fit' for w in self._rows),cal_witnesses=sum(w.split=='cal'for w in self._rows),
                    fit_groups=sum(s=='fit'for s in self._groups.values()),cal_groups=sum(s=='cal'for s in self._groups.values()),
                    factors={k:dict(v.metrics)for k,v in sorted(self._fit.items())},
                    native_updates=0,inference_steering=False,heldout_fit=False,
                    thresholds=dict(min_pairs=self.min_pairs,min_groups=self.min_groups,min_fit_residual=self.min_fit_residual,
                                    min_cal_capture=self.min_cal_capture,min_cal_advantage=self.min_cal_advantage,
                                    max_cal_unrelated=self.max_cal_unrelated,blend=self.blend,allow_unknown_factor_values=self.allow_unknown_factor_values))

    def propose(self,w,factor,mode='selective',*,guard=None):
        require(self._frozen and type(w)is NativeReadWitness and mode in ('selective','norm_sham','direction_sham','stock'),
                'frozen basis / known mode')
        values=w.validate();x=w.read.astype(np.float64)
        require(len(x)==self._dim and w.evidence_class==self._evidence and w.split in ('fit','cal','heldout'),'read evidence scope')
        require(factor in values,'no source-witnessed factor route')
        model=self._fit.get(factor);orig=float(np.linalg.norm(x))
        known=sha(canon(values[factor]))in self._fit_values.get(factor,set())
        status='stock'
        candidate=x.copy();new=x.copy();nuisance_norm=0.;active_norm=0.
        if not w.eventful:
            status='eventless_abstain'
        elif model is None or not model.qualified:
            status='factor_unqualified_abstain'
        elif not known and not self.allow_unknown_factor_values:
            status='unknown_factor_value_abstain'
        elif mode!='stock':
            res=null(x[None,:],model.nuisance)[0]
            direct=(x@model.q)@model.q.T
            candidate=(1-self.blend)*res+self.blend*direct
            candidate=cap_norm(candidate,orig)
            cn=float(np.linalg.norm(candidate))
            if mode=='selective':new=candidate
            elif mode=='norm_sham':new=x*cn/max(orig,1e-12)
            else:
                sh=(x@model.sham)@model.sham.T
                sh=(1-self.blend)*res+self.blend*sh
                n=float(np.linalg.norm(sh))
                if n<=1e-12:
                    # For a degenerate sham, explicit deterministic direction
                    # in the same nuisance null; if no null, no intervention.
                    sh=model.sham[:,0]if model.sham.shape[1]else res
                    n=float(np.linalg.norm(sh))
                new=sh*cn/n if n>1e-12 else np.zeros_like(x)
            require(float(np.linalg.norm(new))<=orig*(1+1e-10),'direction amplification')
            status='qualified_source_factor'
        pre_match=abs(float(np.linalg.norm(new))-float(np.linalg.norm(candidate)))<=1e-9*max(1.,orig)
        cap=1.;before=after=None
        if guard is not None and status=='qualified_source_factor':
            require(type(guard)is dict and set(guard)=={'W','error','gain','X','targets','floor'},'explicit separate margin guard')
            cap,before,after=radial_margin_guard(guard['W'],new,guard['error'],guard['gain'],guard['X'],
                                                guard['targets'],guard['floor'])
            new=new*cap
        if model is not None:
            nuisance_norm=float(np.linalg.norm(new@model.nuisance));active_norm=float(np.linalg.norm(new@model.q))
        b=np.asarray(new,dtype='<f4').tobytes()
        return CreditReceipt(b,w.read_sha,sha(b),factor,mode,status,orig,float(np.linalg.norm(np.frombuffer(b,dtype='<f4').astype(np.float64))),
                             float(np.linalg.norm(candidate)),nuisance_norm,active_norm,cap,before,after,pre_match,self._fit_sha,known)
