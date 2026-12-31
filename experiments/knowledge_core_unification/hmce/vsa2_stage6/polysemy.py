"""Immutable source-qualified predicate-local context topology.
Observed context features, not a word->label table. All learned prototypes
and admission thresholds derived from fit/cal groups; source type annotation
required, source journal never accepts model predictions.
"""
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from hashlib import sha256
import json,re
import numpy as np
from ...hkb.lattice import Field

MODES=('stock','native','lexical','hybrid')
def dump(o):return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(o):return sha256(dump(o)).hexdigest()
def unit(x):
    z=np.asarray(x,float);return z/max(float(np.linalg.norm(z)),1e-12)
def frozen(x,width):
    x=np.ascontiguousarray(x,dtype='<f8')
    if x.shape!=(width,) or not np.isfinite(x).all():raise ValueError('bounded source feature')
    return np.frombuffer(x.tobytes(),dtype='<f8')
def lex_features(text,ids):
    # BPE unigram and context word/character form features. No semantic lookup.
    a=np.zeros(768)
    terms=re.findall(r'[a-z]+',text.lower())
    def add(key,w):
        h=sha256(key.encode()).digest();a[int.from_bytes(h[:8],'little')%len(a)]+=w*(-1 if h[8]&1 else 1)
    for t in ids:add('b:'+str(t),.45)
    for w in terms:
        add('w:'+w,1.)
        s='^'+w+'$'
        for k in (3,4):
            for i in range(len(s)-k+1):add('c:'+s[i:i+k],.21)
    for a0,b in zip(terms,terms[1:]):add('p:'+a0+' '+b,.20)
    return unit(a)
@dataclass(frozen=True)
class Source:
    text:str
    ids:tuple
    span:tuple
    stock:np.ndarray
    native:np.ndarray
    lexical:np.ndarray
    def __post_init__(self):
        object.__setattr__(self,'ids',tuple(self.ids));object.__setattr__(self,'span',tuple(self.span))
        if len(self.span)!=2 or any(type(i) is not int for i in self.span):raise ValueError('predicate span')
        if not isinstance(self.text,str) or not self.text or not 1<=len(self.ids)<=128 or any(type(i) is not int or not 0<=i<50257 for i in self.ids):
            raise ValueError('native source')
        a,b=self.span
        if not 0<=a<b<=len(self.ids) or b-a==len(self.ids):raise ValueError('observed predicate span')
        for n,d in (('stock',64),('native',128),('lexical',768)):object.__setattr__(self,n,frozen(getattr(self,n),d))
    @property
    def key(self):return self.ids[slice(*self.span)]
    @cached_property
    def content(self):return digest((self.text,self.ids,self.span))
    @cached_property
    def observation_pin(self):return digest((self.text,self.ids))
    @cached_property
    def pin(self):return digest((self.content,*(sha256(getattr(self,n).tobytes()).hexdigest() for n in ('stock','native','lexical'))))
    def feature(self,mode):
        if mode=='stock':return self.stock
        if mode=='native':return self.native
        if mode=='lexical':return self.lexical
        if mode=='hybrid':return np.r_[np.sqrt(.25)*unit(self.native),np.sqrt(.75)*unit(self.lexical)]
        raise ValueError('mode')
    def wire(self):return dict(text=self.text,ids=self.ids,span=self.span,stock=self.stock.tolist(),native=self.native.tolist(),lexical=self.lexical.tolist())
    @classmethod
    def open(cls,d):return cls(d['text'],tuple(d['ids']),tuple(d['span']),d['stock'],d['native'],d['lexical'])
def observe(core,row):
    ids=tuple(core.encode_text(row.text));pieces=[core.decode_tokens([i]) for i in ids]
    if ''.join(pieces)!=' '+row.text:raise ValueError('unverified byte alignment')
    ends=np.cumsum([len(x) for x in pieces]);starts=np.r_[0,ends[:-1]];a,b=row.span
    hit=np.flatnonzero((ends>a+1)&(starts<b+1))
    if not len(hit) or ends[hit[-1]]!=b+1 or ''.join(pieces[hit[0]:hit[-1]+1]).strip()!=row.text[a:b]:raise ValueError('predicate cuts BPE token')
    lo,hi=int(hit[0]),int(hit[-1]+1)
    v=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids])
    stock=unit(core.compute_stimulus_vec64(list(ids)).detach().float().cpu().numpy())
    assert core.last_temporal_report['mode']=='normal'
    events=int(core.last_temporal_report['event_count']);left,right=v[:lo],v[hi:]
    context=np.concatenate([left,right])
    native=unit(np.r_[unit(context.mean(0)),unit(np.mean(np.linspace(-1,1,len(context))[:,None]*context,axis=0))])
    lex=lex_features(row.text[:a]+' '+row.text[b:],ids[:lo]+ids[hi:])
    return Source(row.text,ids,(lo,hi),stock,native,lex),events
@dataclass(frozen=True)
class Witness:
    group:str
    source:Source
    partition:str
    sense:str|None
    field:Field|None
    origin:str='observed'
    def __post_init__(self):
        if type(self.source) is not Source or type(self.group) is not str or not self.group or (self.sense is not None and (type(self.sense) is not str or not self.sense)) or self.origin!='observed' or self.partition not in ('fit','cal') or (self.sense is None)!=(self.field is None) or (self.partition=='fit' and self.sense is None):
            raise ValueError('independent typed source evidence')
        if self.field is not None:
            if not isinstance(self.field,Field) or not self.field.rows:raise ValueError('typed annotation required')
            object.__setattr__(self,'field',Field(tuple((i,l,tuple(w)) for i,l,w in self.field.rows)))
    @cached_property
    def pin(self):return digest((self.group,self.source.pin,self.partition,self.sense,None if self.field is None else self.field.rows,self.origin))
    def wire(self):return dict(group=self.group,source=self.source.wire(),partition=self.partition,sense=self.sense,field=None if self.field is None else self.field.rows,origin=self.origin)
    @classmethod
    def open(cls,d):
        f=d['field'];return cls(d['group'],Source.open(d['source']),d['partition'],d['sense'],None if f is None else Field(tuple((i,l,tuple(w)) for i,l,w in f)),d['origin'])
@dataclass(frozen=True)
class Region:
    sense:str
    centers:tuple
    field:Field
    fit_groups:tuple
    @cached_property
    def pin(self):return digest((self.sense,self.centers,self.field.rows,self.fit_groups))

def centers(x,k):
    x=np.stack(x);base=unit(x.mean(0))
    if k==1 or len(x)<4:return (tuple(base),)
    # Farthest-pair seeded k-means, group-balanced single source per group.
    i,j=np.unravel_index(np.argmin(x@x.T), (len(x),len(x)))
    c=np.stack([x[i],x[j]])
    for _ in range(12):
        labels=np.argmax(x@c.T,axis=1)
        if min(np.bincount(labels,minlength=2))<2:return (tuple(base),)
        new=np.stack([unit(x[labels==i].mean(0)) for i in (0,1)])
        if np.allclose(c,new,rtol=0,atol=1e-12):break
        c=new
    return tuple(tuple(z) for z in c)
def raw(regions,source,mode):
    if not regions:return None,2.,0.
    z=unit(source.feature(mode));r=sorted((max(float(np.dot(z,c)) for c in p.centers),p.sense) for p in regions)
    best,s=r[-1];margin=best-r[-2][0] if len(r)>1 else best
    return s,float(1-best),float(margin)

@dataclass(frozen=True)
class Chart:
    regions:tuple
    radius:float
    margin:float
    qualified:tuple
    topology:int
    cal_correct:int
    cal_wrong:int
    @cached_property
    def pin(self):return digest((tuple(r.pin for r in self.regions),self.radius,self.margin,self.qualified,self.topology,self.cal_correct,self.cal_wrong))
    def read(self,s,mode):
        y,d,m=raw(self.regions,s,mode)
        if y not in self.qualified or d>self.radius or m<self.margin:return None,d,m
        return next(r for r in self.regions if r.sense==y),d,m
def compile_chart(rows,mode,adaptive):
    fit=[r for r in rows if r.partition=='fit'];cal=[r for r in rows if r.partition=='cal']
    # Each region must be supported by independent fit and validation witnesses
    # with the same exact typed annotation. Contradiction disqualifies region.
    def make(k):
        out=[]
        for sense in sorted({r.sense for r in fit}):
            f=[r for r in fit if r.sense==sense];v=[r for r in cal if r.sense==sense]
            if len(f)<3 or len(v)<2 or len({r.field.rows for r in f+v})!=1:continue
            out.append(Region(sense,centers([unit(r.source.feature(mode)) for r in f],k),f[0].field,tuple(sorted(r.group for r in f))))
        return tuple(out)
    # Choose region topology on first calibration groups, admission on remaining
    # calibration groups. Neither ever sees held phrases.
    choose=[];gate=[]
    for sense in sorted({r.sense or '' for r in cal}):
        rows0=sorted([r for r in cal if (r.sense or '')==sense],key=lambda r:r.group)
        choose+=rows0[::2];gate+=rows0[1::2]
    models=[]
    for k in (1,2) if adaptive else (1,):
        rr=make(k);p=[raw(rr,w.source,mode) for w in choose]
        # Include unknowns in topology evaluation by separation from correct
        # nearest. Number of local centers is the tie-break complexity penalty.
        ok=sum(y==w.sense and y is not None for (y,_,_),w in zip(p,choose))
        bad=sum(y!=w.sense and w.sense is not None for (y,_,_),w in zip(p,choose))
        models.append((ok,-bad,-sum(len(r.centers) for r in rr),k,rr))
    _,_,_,k,rr=max(models,key=lambda v:v[:3])
    p=[(*raw(rr,w.source,mode),w.sense) for w in gate]
    best=None
    for radius in sorted({d for y,d,m,t in p if y==t and y is not None}):
        for margin in sorted({max(m,1e-8) for y,d,m,t in p if y==t and y is not None}):
            a=[(y,t) for y,d,m,t in p if y is not None and d<=radius+1e-12 and m>=margin-1e-12]
            ok=[y for y,t in a if y==t];bad=len(a)-len(ok)
            if bad or len(ok)<1:continue
            score=(len(ok),len(set(ok)),-radius,margin)
            if best is None or score>best[0]:best=(score,radius,margin,tuple(sorted(set(ok))))
    if best is None:return Chart(rr,0.,2.,(),k,0,0)
    score,radius,margin,qualified=best
    return Chart(rr,radius+1e-12,max(margin-1e-12,1e-8),qualified,k,score[0],0)

@dataclass(frozen=True)
class LocalChart:
    regions:tuple
    topology:int
    weights:tuple
    gates:tuple
    cal_correct:int
    cal_wrong:int=0
    @property
    def qualified(self):return tuple(q[0] for q in self.gates)
    @property
    def radius(self):return max((q[1] for q in self.gates),default=0.)
    @property
    def margin(self):return min((q[2] for q in self.gates),default=2.)
    @cached_property
    def pin(self):return digest((tuple(r.pin for r in self.regions),self.topology,self.weights,self.gates,self.cal_correct))
    def score(self,src,mode):
        if not self.regions:return None,2.,0.
        z=unit(src.feature(mode));w=np.asarray(self.weights)
        scores=z@w
        order=np.argsort(scores);idx=int(order[-1]);r=self.regions[idx]
        d=1.-max(float(z@c) for c in r.centers)
        margin=float(scores[idx]-scores[order[-2]]) if len(order)>1 else float(scores[idx])
        return r.sense,d,margin
    def read(self,s,mode):
        y,d,m=self.score(s,mode)
        g={a:(b,c) for a,b,c in self.gates}.get(y)
        if g is None or d>g[0] or m<g[1]:return None,d,m
        return next(r for r in self.regions if r.sense==y),d,m

def compile_local(rows,mode,adaptive):
    fit=[r for r in rows if r.partition=='fit'];cal=[r for r in rows if r.partition=='cal']
    # Select K with the first independent half of calibration, local gate
    # with second half. Classification weights fit exclusively from fit groups.
    choose=[];gate=[]
    for sense in sorted({r.sense or '' for r in cal}):
        rr=sorted([r for r in cal if (r.sense or '')==sense],key=lambda r:r.group)
        choose+=rr[::2];gate+=rr[1::2]
    models=[]
    for k in (1,2) if adaptive else (1,):
        rr=[]
        for sense in sorted({r.sense for r in fit}):
            f=[r for r in fit if r.sense==sense];v=[r for r in cal if r.sense==sense]
            if len(f)<3 or len(v)<2 or len({r.field.rows for r in f+v})!=1:continue
            rr.append(Region(sense,centers([unit(r.source.feature(mode)) for r in f],k),f[0].field,tuple(sorted(r.group for r in f))))
        rs=tuple(rr);labels={r.sense:i for i,r in enumerate(rs)}
        data=[r for r in fit if r.sense in labels]
        if not data:
            models.append((0,0,0,LocalChart((),k,(),(),0)));continue
        X=np.stack([unit(r.source.feature(mode)) for r in data]);Y=np.eye(len(rs))[[labels[r.sense] for r in data]]
        W=X.T@np.linalg.solve(X@X.T+.35*np.eye(len(X)),Y)
        p=LocalChart(rs,k,tuple(tuple(row) for row in W),(),0)
        # Topology selection: how well nearest-region occupancy separates
        # independently held fit-family regions. Classifier scores unchanged.
        ok=sum(raw(rs,w.source,mode)[0]==w.sense and w.sense is not None for w in choose)
        bad=sum(raw(rs,w.source,mode)[0]!=w.sense and w.sense is not None for w in choose)
        models.append((ok,-bad,-sum(len(r.centers) for r in rs),p))
    p=max(models,key=lambda v:v[:3])[-1]
    measured=[(*p.score(w.source,mode),w.sense) for w in gate]
    gates=[];correct=0
    for r in p.regions:
        vals=[(d,m,t) for y,d,m,t in measured if y==r.sense]
        best=None
        for radius in sorted({d for d,m,t in vals if t==r.sense}):
            for margin in sorted({max(m,1e-8) for d,m,t in vals if t==r.sense}):
                admits=[t for d,m,t in vals if d<=radius+1e-12 and m>=margin-1e-12]
                if not admits or any(t!=r.sense for t in admits):continue
                score=(len(admits),-radius,margin)
                if best is None or score>best[0]:best=(score,radius,margin)
        if best:
            score,radius,margin=best;gates.append((r.sense,radius+1e-12,max(margin-1e-12,1e-8)));correct+=score[0]
    return LocalChart(p.regions,p.topology,p.weights,tuple(gates),correct)

@dataclass(frozen=True)
class Candidate:
    status:str
    generation:str
    source_pin:str
    sense:str|None
    field:Field|None
    distance:float
    margin:float
    execution_permitted:bool=False

class Memory:
    """Immutable journal and charts. Only the touched predicate is recompiled."""
    def __setattr__(self,name,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable derived generation')
        object.__setattr__(self,name,value)
    def __init__(self,mode='hybrid',adaptive=True,journal=(),revoked=(),*,policy='global',old=None,touched=None):
        if mode not in MODES or type(adaptive) is not bool or policy not in ('global','local-contrast'):raise ValueError('policy')
        self.mode,self.adaptive,self.journal,self.revoked,self.policy=mode,adaptive,tuple(journal),tuple(revoked),policy
        journal,revoked=self.journal,self.revoked
        if any(type(w) is not Witness for w in journal) or len(set(revoked))!=len(revoked):raise ValueError('canonical evidence journal')
        ids={w.pin for w in journal}
        if len(ids)!=len(journal) or len({w.group for w in journal})!=len(journal) or len({w.source.observation_pin for w in journal})!=len(journal) or not set(revoked)<=ids:
            raise ValueError('duplicate/nonexistent evidence')
        keys={w.source.key for w in journal}
        self.charts={}
        # Reuse only from matching policy and independently equal ACTIVE
        # evidence, never trust caller-supplied touched hints.
        if old is not None and (type(old) is not Memory or (old.mode,old.adaptive,old.policy)!=(mode,adaptive,policy)):
            raise ValueError('foreign chart cache')
        active={}
        for w in journal:
            if w.pin not in revoked:active.setdefault(w.source.key,[]).append(w)
        old_active={}
        if old is not None:
            for w in old.journal:
                if w.pin not in old.revoked:old_active.setdefault(w.source.key,[]).append(w.pin)
        for key in sorted(keys):
            current=active.get(key,[])
            if old is not None and key in old.charts and [w.pin for w in current]==old_active.get(key,[]):
                self.charts[key]=old.charts[key]
            else:self.charts[key]=(compile_local if policy=='local-contrast' else compile_chart)(current,mode,adaptive)
        self.theta=digest(('predicate-context-v2',mode,adaptive,policy,64,3))
        self.pin=digest((self.theta,tuple(w.pin for w in journal),self.revoked,tuple((k,v.pin) for k,v in sorted(self.charts.items()))))
        self.charts=MappingProxyType(self.charts);self._sealed=True
    def update(self,add=(),revoke=(),*,expected_pin):
        add,revoke=tuple(add),tuple(revoke)
        if expected_pin!=self.pin or any(type(w) is not Witness for w in add) or len(set(revoke))!=len(revoke) or set(revoke)&set(self.revoked):
            raise ValueError('stale/invalid transaction')
        j=self.journal+tuple(add);r=tuple(sorted(self.revoked+tuple(revoke)))
        touched={w.source.key for w in add}|{w.source.key for w in j if w.pin in revoke}
        return Memory(self.mode,self.adaptive,j,r,policy=self.policy,old=self,touched=touched)
    def read(self,source,*,expected_pin,expected_source_pin):
        def refuse(status,d=2.,m=0.):return Candidate(status,self.pin,source.pin,None,None,d,m)
        if expected_pin!=self.pin or expected_source_pin!=source.pin:return refuse('stale_source_or_generation')
        c=self.charts.get(source.key)
        if c is None:return refuse('unknown_predicate')
        region,d,m=c.read(source,self.mode)
        if region is None:return refuse('unknown_or_ambiguous',d,m)
        return Candidate('candidate_only',self.pin,source.pin,region.sense,region.field,d,m)
    def snapshot(self):
        return dump(dict(version=1,mode=self.mode,adaptive=self.adaptive,policy=self.policy,journal=[w.wire() for w in self.journal],revoked=self.revoked,pin=self.pin))
    @classmethod
    def restore(cls,raw,*,expected_pin):
        d=json.loads(raw);m=cls(d['mode'],d['adaptive'],tuple(Witness.open(w) for w in d['journal']),tuple(d['revoked']),policy=d['policy'])
        if m.pin!=expected_pin or m.snapshot()!=raw:raise ValueError('foreign or damaged journal')
        return m


@dataclass(frozen=True)
class Alternative:
    identity:str
    mass:float
    source:Source
    expected_source_pin:str
    def __post_init__(self):
        if type(self.identity) is not str or not self.identity or type(self.mass) not in (int,float) or not np.isfinite(self.mass) or not 0<self.mass<=1 or type(self.source) is not Source:raise ValueError('source-supplied branch declaration')

def read_alternatives(memory,alternatives,*,expected_pin):
    """External correlated interpretation branches, no inferred masses.
    All-or-none qualification: failed branch cannot silently be renormalized.
    Source branch probabilities are a fixture assertion, not factual authority.
    """
    alternatives=tuple(alternatives)
    if not 1<=len(alternatives)<=8 or any(type(a) is not Alternative for a in alternatives) or len({a.identity for a in alternatives})!=len(alternatives) or len({a.source.pin for a in alternatives})!=len(alternatives) or abs(sum(a.mass for a in alternatives)-1)>1e-12:
        raise ValueError('bounded source alternatives with exact unit mass')
    rows=tuple((a.identity,a.mass,memory.read(a.source,expected_pin=expected_pin,expected_source_pin=a.expected_source_pin)) for a in alternatives)
    return dict(status='candidate_alternatives' if all(c.field is not None for _,_,c in rows) else 'alternative_refused',
                rows=rows,execution_permitted=False)
