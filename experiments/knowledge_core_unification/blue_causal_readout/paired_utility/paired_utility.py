"""Paired observed utility and budget gates. Detached math, not a native runtime."""
from dataclasses import dataclass
import numpy as np
from collections import defaultdict

ACTS=('reread','hkb','attractor','role','trajectory','ca3','fact')
COST=.025
MARGIN=.015
N=6
@dataclass(frozen=True)
class Outcome:
    tokens: tuple
    eos: bool
    target: tuple
    ticks: int
    work: int
    def validate(self):
        if (type(self.target)is not tuple or not self.target or type(self.tokens)is not tuple
            or any(not isinstance(t,(int,np.integer)) or isinstance(t,(bool,np.bool_)) or t<0 for t in self.tokens+self.target)
            or type(self.eos)is not bool or type(self.ticks)is not int or type(self.work)is not int
            or self.ticks<0 or self.work<0): raise ValueError('invalid outcome')
    @property
    def complete(self): return self.tokens==self.target and self.eos
    @property
    def prefix(self):
        n=0
        for a,b in zip(self.tokens,self.target):
            if a!=b: break
            n+=1
        return n/len(self.target)
    @property
    def quality(self):
        # Natural EOS matters only when content is correct; early EOS is not rewarded.
        return float(self.complete)+.25*self.prefix
@dataclass(frozen=True)
class Paired:
    source: str
    receipt: str
    snapshot: str
    depth: int
    x: tuple
    baseline: Outcome
    candidates: tuple # (action,snapshot,outcome)
    def validate(self):
        if (any(type(v)is not str or not v for v in (self.source,self.receipt,self.snapshot))
            or type(self.depth)is not int or self.depth not in (1,2) or type(self.x)is not tuple
            or type(self.candidates)is not tuple): raise ValueError('identity missing')
        x=np.asarray(self.x,float)
        if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('invalid observed input')
        self.baseline.validate()
        if tuple(action for action,_,_ in self.candidates)!=ACTS:raise ValueError('missing or duplicate arm')
        for action,snapshot,o in self.candidates:
            o.validate()
            if snapshot!=self.snapshot or o.target!=self.baseline.target:raise ValueError('unmatched paired arm')
            if o.ticks!=self.baseline.ticks+1 or o.work!=self.baseline.work+1:raise ValueError('unmatched budget')
        return self
    def gains(self):
        self.validate()
        return np.array([o.quality-self.baseline.quality-COST*(o.work-self.baseline.work) for _,_,o in self.candidates])
@dataclass(frozen=True)
class Learned:
    weights: tuple
    fit_sources: frozenset
    ndim: int
    def __post_init__(self):
        if type(self.ndim)is not int or self.ndim<1 or type(self.weights)is not tuple or len(self.weights)!=2 or type(self.fit_sources)is not frozenset:
            raise ValueError('invalid learned model')
        ws=[]
        for w in self.weights:
            a=np.asarray(w,dtype=np.float64)
            if a.shape!=(self.ndim,len(ACTS)) or not np.isfinite(a).all():raise ValueError('invalid learned weights')
            ws.append(np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape))
        object.__setattr__(self,'weights',tuple(ws))
    def predict(self,x,depth):
        # API sees pre-action observables only. No target, outcome, receipt ID or source key.
        x=np.asarray(x,float)
        if x.shape!=(self.ndim,) or not np.isfinite(x).all() or type(depth)is not int or depth not in (1,2):raise ValueError('bad observable state')
        p=x@self.weights[depth-1]
        if not np.isfinite(p).all():raise ValueError('nonfinite prediction')
        return p
    def choose(self,x,depth,margin=MARGIN):
        p=self.predict(x,depth); order=np.argsort(p)
        if isinstance(margin,(bool,np.bool_)) or not np.isfinite(margin) or margin<0:raise ValueError('invalid margin')
        if p[order[-1]]-p[order[-2]]<=margin or p[order[-1]]-p[0]<=margin:
            return 0,float(p[0]),False # registered generic reread, not arbitrary winning tie
        return int(order[-1]),float(p[order[-1]]),True
def fit(rows):
    if not rows: raise ValueError('empty FIT')
    ids=set(); groups=defaultdict(list)
    for r in rows:
        r.validate()
        identity=(r.source,r.receipt)
        if identity in ids: raise ValueError('duplicate evidence')
        ids.add(identity);groups[r.depth].append(r)
    if set(groups)!={1,2}:raise ValueError('both depths required')
    d=len(rows[0].x); ws=[]
    for depth in (1,2):
        X=np.array([r.x for r in groups[depth]],float)
        Y=np.stack([r.gains() for r in groups[depth]])
        if X.shape[1]!=d:raise ValueError('width drift')
        reg=np.eye(d)*15;reg[0,0]=1e-8
        w=np.linalg.solve(X.T@X+reg,X.T@Y);w.setflags(write=False);ws.append(w)
    return Learned(tuple(ws),frozenset(r.source for r in rows),d)
def ensure_disjoint(a,b):
    if set(a)&set(b):raise ValueError('non-disjoint sources')

# Synthetic fixture with explicit operator-selective evidence and natural termination.
# Only synthetic environment and receipt evaluator see target.
def case(seed,i,domain):
    r=np.random.default_rng(seed*10000+i)
    kind=int(r.integers(1,len(ACTS)))
    target=tuple(map(int,r.integers(0,N,size=2)))
    complex_=bool(r.random()<.58)
    d=r.normal(0,.55,len(ACTS)-1);d[kind-1]+=1.3 if complex_ else .65
    if domain=='shift': d[kind-1]-=.40
    z=r.normal(0,.75,(3,N))
    z[0,target[0]]+=1.4 if complex_ else 2.8
    z[1,target[1]]+=.7 if complex_ else 2.5
    z[2,0]+=1.15 if complex_ else 2.4 # EOS vs nontermination alternatives
    return (seed,i,domain,kind,target,complex_,d,z)
def observed(c,z,history,sham=False):
    d=c[6].copy()
    if sham: d=np.roll(d,2)
    s=np.sort(z,axis=1)
    h=np.bincount(history,minlength=len(ACTS))
    return np.r_[1,d,s[:,-1]-s[:,-2],h,float(len(history))]
def outcome(c,z,depth):
    return Outcome(tuple(map(int,np.argmax(z[:2],axis=1))),int(np.argmax(z[2]))==0,c[4],depth,depth)
def step(c,z,a,depth):
    seed,i,domain,kind,target,complex_,_,_=c
    r=np.random.default_rng(seed*1000000+i*100+10*depth+a)
    delta=r.normal(0,.62,z.shape)
    if a==kind:
        # Distinct diagnostic-related new evidence improves continuation and closure.
        delta[0,target[0]]+=.7
        delta[1,target[1]]+=2.0 if complex_ else .8
        delta[2,0]+=1.25
    elif a==0:
        delta[0,target[0]]+=.30;delta[1,target[1]]+=.23;delta[2,0]+=.15
    else:
        delta[0,target[0]]+=.05;delta[1,target[1]]+=.05
    return z+delta
def receipt(c,z,history):
    dep=len(history)+1; tag=f'{c[0]}:{c[1]}:{history}'
    return Paired(str(c[0]),tag,tag,dep,tuple(observed(c,z,history)),
                  outcome(c,z,dep),tuple((name,tag,outcome(c,step(c,z,a,dep),dep+1)) for a,name in enumerate(ACTS)))
def training(cases):
    for c in cases:
        yield receipt(c,c[7],())
        for a in range(len(ACTS)):yield receipt(c,step(c,c[7],a,1),(a,))
def evaluate(model,cases,arm,threshold=.1):
    if arm not in ('adaptive','fixed','sham','reread','single','triple'):raise ValueError('unknown arm')
    ensure_disjoint(model.fit_sources,{str(c[0]) for c in cases})
    remain=len(cases); rows=[]
    for i,c in enumerate(cases):
        z=c[7].copy();hist=[];totalgain=0.;ties=0;forced_n=0
        for depth in (1,2):
            a,p,qualified=model.choose(observed(c,z,tuple(hist),arm=='sham'),depth)
            ties+=not qualified
            if arm=='reread':a=0
            if arm in ('adaptive','sham'):
                if remain<=0:break
                force=remain>2*(len(cases)-i-1)
                price=threshold+.22*((len(cases)-remain)-i)/np.sqrt(i+1)
                if not force and p<price:break
                forced_n+=force
                if force and p<price:a=0
                remain-=1
            elif arm=='single' or (arm in ('fixed','reread') and depth==2):break
            old=outcome(c,z,depth);z=step(c,z,a,depth);hist.append(a)
            totalgain+=outcome(c,z,depth+1).quality-old.quality-COST
        o=outcome(c,z,1+len(hist))
        rows.append(dict(source=str(c[0]),complete=int(o.complete),prefix=o.prefix,eos=int(o.eos),
                         cost=o.work,ticks=o.ticks,quality=o.quality,net=o.quality-COST*(o.work-1),
                         gain=totalgain,complex=c[5],domain=c[2],history=hist,refused_choice=ties,forced=forced_n))
    if arm in ('adaptive','sham') and remain!=0:raise AssertionError('budget imbalance')
    return rows
def stats(rows):
    return dict(n=len(rows),complete=sum(x['complete'] for x in rows),eos=sum(x['eos'] for x in rows),
                quality=sum(x['quality'] for x in rows),net=sum(x['net'] for x in rows),cost=sum(x['cost'] for x in rows),
                ticks=sum(x['ticks'] for x in rows),simple=[sum(x['complete'] for x in rows if not x['complex']),sum(not x['complex'] for x in rows)],
                complex=[sum(x['complete'] for x in rows if x['complex']),sum(x['complex'] for x in rows)],
                refused_choice=sum(x['refused_choice'] for x in rows),forced=sum(x['forced'] for x in rows),
                depth=[sum(x['ticks']==k for x in rows) for k in (1,2,3)])
def calibrate(model,groups):
    # Candidate threshold and activation gate on multiple independent CAL sources.
    identities=[{str(c[0]) for c in g}for g in groups]
    if len(identities)<2 or any(len(v)!=1 for v in identities):
        raise ValueError('need multiple separate CAL sources')
    sources=set().union(*identities)
    ensure_disjoint(model.fit_sources,sources)
    if len(sources)!=len(groups):raise ValueError('need multiple separate CAL sources')
    baseline=[stats(evaluate(model,g,'fixed')) for g in groups]
    candidates=[]
    for t in (0,.025,.05,.10,.15,.25,.4):
        result=[stats(evaluate(model,g,'adaptive',t)) for g in groups]
        gains=[r['net']-b['net'] for r,b in zip(result,baseline)]
        complete=[r['complete']-b['complete'] for r,b in zip(result,baseline)]
        # No policy enable if any independent group lacks positive utility and full completion gain.
        if all(g>1e-6 and c>0 for g,c in zip(gains,complete)):candidates.append((min(gains),sum(gains),t))
    if not candidates:return dict(enabled=False,threshold=None,cal_sources=sorted(sources),qualified=0)
    candidates.sort(reverse=True)
    if len(candidates)>1 and np.allclose(candidates[0][:2],candidates[1][:2],rtol=0,atol=1e-10):
        return dict(enabled=False,threshold=None,cal_sources=sorted(sources),qualified=len(candidates),reason='CAL tie')
    return dict(enabled=True,threshold=candidates[0][2],cal_sources=sorted(sources),qualified=len(candidates))
def sweep():
    worlds=[]
    for w in range(8):
        s=18100+10*w
        fitcases=[case(s,i,'fit') for i in range(100)]+[case(s+1,i,'fit') for i in range(100)]
        calgroups=[[case(s+j,i,'cal') for i in range(64)] for j in (2,3)]
        heldgroups=[[case(s+j,i,'shift' if i%2 else 'held') for i in range(96)] for j in (4,5)]
        model=fit(list(training(fitcases))); gate=calibrate(model,calgroups)
        ensure_disjoint(gate['cal_sources'],{str(c[0]) for g in heldgroups for c in g})
        result={a:stats([x for g in heldgroups for x in evaluate(model,g,a,gate['threshold'] if gate['enabled'] else .1)]) for a in ('single','reread','fixed','triple','adaptive','sham')}
        # The registered policy falls back to fixed when CAL refuses; the adaptive result stays diagnostic only.
        result['qualified_policy']=result['adaptive'] if gate['enabled'] else result['fixed']
        worlds.append(dict(world=w,gate=gate,result=result))
    return dict(status='detached synthetic receipt qualification only; zero native ticks',worlds=worlds)
if __name__=='__main__':
    import json
    print(json.dumps(sweep(),sort_keys=True,separators=(',',':')))

