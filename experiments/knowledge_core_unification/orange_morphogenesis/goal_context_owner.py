"""M81 immutable current state + desired goal candidate with source proofs.
One measured raw frame provides both current-state views and chart input.
Externally witnessed endpoint identities, not action IDs in query.
Detached research owner, candidate-only.
"""
from dataclasses import dataclass,field,replace,astuple
import numpy as np
from .intervention_geometry import _pin,Prediction
from .benchmark_hapt_effects import vector
from .benchmark_sensor_state_geometry import feature as state_feature
from .local_dendritic_intervention import unit
from .cue_grounded_refinement import relmse
from .numeric_leaf_support import threshold,qualify

def frame(x):
    a=np.asarray(x,float)
    if a.shape!=(64,6) or not np.isfinite(a).all() or np.max(abs(a))>1000:raise ValueError('bounded measured pre/post frame')
    return tuple(tuple(map(float,row)) for row in a)
def point(x):
    a=np.asarray(x,float)
    if a.shape!=(64,) or not np.isfinite(a).all() or np.linalg.norm(a)<1e-12:raise ValueError('numeric cue')
    return tuple(map(float,a))
@dataclass(frozen=True)
class Evidence:
    group:str
    participant:str
    role:str
    state:str
    goal:str|None
    before:tuple
    after:tuple
    cues:tuple
    def digest(self):return _pin(('goal-context-evidence.v1',astuple(self)))
def state_source(group,participant,role,state,measured,cues):
    if role not in ('state_fit','state_cal') or not state or not cues:return _bad()
    return Evidence(group,participant,role,state,None,frame(measured),(),tuple(point(q) for q in cues))
def transition_source(group,participant,role,state,goal,before,after):
    if role not in ('transition_fit','transition_cal') or not state or not goal or state==goal:return _bad()
    return Evidence(group,participant,role,state,goal,frame(before),frame(after),())
def negative_source(group,cue):
    return Evidence(group,'authored:'+group,'negative','',None,(),(),(point(cue),))
def _bad():raise ValueError('canonical evidence')
@dataclass(frozen=True)
class Registry:
    source_pin:str
    rows:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('goal-context-registry.v1',self.source_pin,self.rows))
    def current(self):return self._seal==self.digest()
def issue_registry(source_pin,rows):
    rows=tuple(rows)
    if type(source_pin)is not str or len(source_pin)!=64 or any(c not in '0123456789abcdef' for c in source_pin) or not rows or len(rows)>4096 or len({r.group for r in rows})!=len(rows):return _bad()
    for r in rows:
        if type(r)is not Evidence or type(r.group)is not str or not r.group or type(r.participant)is not str or not r.participant:return _bad()
        if r.role in ('state_fit','state_cal'):c=state_source(r.group,r.participant,r.role,r.state,r.before,r.cues)
        elif r.role in ('transition_fit','transition_cal'):c=transition_source(r.group,r.participant,r.role,r.state,r.goal,r.before,r.after)
        elif r.role=='negative':c=negative_source(r.group,r.cues[0]) if len(r.cues)==1 else _bad()
        else:return _bad()
        if c!=r:return _bad()
    return seal(Registry(source_pin,tuple(sorted((r.group,r.digest()) for r in rows))))
def seal(o):object.__setattr__(o,'_seal',o.digest());return o
@dataclass(frozen=True)
class Chart:
    state:str
    goal:str
    mu:tuple
    mean:tuple
    basis:tuple
    alpha:tuple
    groups:tuple
    ridge:float
    def predict(self,b):
        x=np.asarray(b);m=np.asarray(self.mean)
        if not self.basis:return m
        return m+((x-np.asarray(self.mu))@np.asarray(self.basis).T)@np.asarray(self.alpha)
@dataclass(frozen=True)
class Owner:
    registry_pin:str
    width:int
    geom:tuple
    raw:tuple
    lex:tuple
    lower:tuple
    state_gate:tuple|None
    lex_gate:tuple|None
    global_groups:tuple
    charts:tuple
    retired:tuple=()
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('goal-context-owner.v1',self.registry_pin,self.width,self.geom,self.raw,self.lex,self.lower,self.state_gate,self.lex_gate,self.global_groups,tuple(astuple(c) for c in self.charts),self.retired))
    def current(self):return self._seal==self.digest()
    def revoke(self,group,registry,*,expected_owner,expected_registry):
        verify(self,registry,expected_owner,expected_registry)
        if group not in dict(registry.rows) or group in self.retired:return _bad()
        return seal(replace(self,retired=tuple(sorted(self.retired+(group,)))))
def verify(o,r,op,rp):
    if type(o)is not Owner or not o.current() or o.digest()!=op or type(r)is not Registry or not r.current() or r.digest()!=rp or o.registry_pin!=rp:return _bad()

def scores(x,protos):
    return {s:float(np.max(np.asarray(v)@unit(x))) for s,v in protos}
def classify(x,protos):
    s=scores(x,protos);rank=sorted(s,key=lambda k:(s[k],k),reverse=True)
    return rank[0],s[rank[0]]-s[rank[1]] if len(rank)>1 else 0.,s[rank[0]]
def numeric(f,width):
    x=np.asarray(f,float);return np.asarray(vector(x,x,width,'boundary_state')),state_feature(x,'gravity_dynamic')
def tuples(protos):return tuple(sorted((s,tuple(tuple(map(float,unit(q))) for q in v)) for s,v in protos.items()))
def fit_chart(state,goal,f,c,width):
    if len(f)<2 or len(c)<2:return _bad()
    def obs(rs):
        b=np.stack([numeric(r.before,width)[0] for r in rs]);y=np.stack([np.asarray(vector(np.asarray(r.after),np.asarray(r.before),width,'boundary_state')) for r in rs])-b
        return b,y
    x,y=obs(f);q,z=obs(c);mu=x.mean(0);mean=y.mean(0);xc=x-mu;yc=y-mean;opts=[(float(np.mean(relmse(mean,z))),0.,(),())]
    for l in (.1,1.,10.):
        a=np.linalg.solve(xc@xc.T+l*np.eye(len(xc)),yc);v=mean+((q-mu)@xc.T)@a;opts.append((float(np.mean(relmse(v,z))),l,tuple(tuple(map(float,r)) for r in xc),tuple(tuple(map(float,r)) for r in a)))
    _,ridge,basis,alpha=min(opts,key=lambda x:x[0]);return Chart(state,goal,tuple(map(float,mu)),tuple(map(float,mean)),basis,alpha,tuple(sorted(r.group for r in f+c)),ridge)

def build(registry,rows,width,*,expected_registry):
    if type(registry)is not Registry or not registry.current() or registry.digest()!=expected_registry or width not in (256,512):return _bad()
    rows=tuple(rows);inventory=dict(registry.rows)
    if len(rows)!=len(inventory) or {r.group:r.digest() for r in rows}!=inventory:return _bad()
    roles={role:[r for r in rows if r.role==role] for role in ('state_fit','state_cal','transition_fit','transition_cal','negative')}
    people={role:{r.participant for r in q} for role,q in roles.items()}
    keys=list(people)
    if any(not q for q in roles.values()) or any(people[a]&people[b] for i,a in enumerate(keys) for b in keys[i+1:]):return _bad()
    geom={};raw={};lex={}
    for r in roles['state_fit']:
        b,g=numeric(r.before,width);raw.setdefault(r.state,[]).append(b);geom.setdefault(r.state,[]).append(g);lex.setdefault(r.state,[]).extend(r.cues)
    if len(geom)<2:return _bad()
    gp,rp,lp=tuples(geom),tuples(raw),tuples(lex);sg=[];lg=[];lower={s:[] for s in geom}
    for r in roles['state_cal']:
        if r.state not in lower:return _bad()
        b,g=numeric(r.before,width);a,m,s=classify(g,gp);sg.append((m,s,int(a==r.state)));lower[r.state].append((scores(g,gp)[r.state],scores(b,rp)[r.state]))
        for q in r.cues:
            a,m,s=classify(q,lp);lg.append((m,s,int(a==r.state)))
    for r in roles['negative']:
        a,m,s=classify(r.cues[0],lp);lg.append((m,s,0))
    if any(not v for v in lower.values()):return _bad()
    lb=tuple(sorted((k,min(v[0] for v in q),min(v[1] for v in q)) for k,q in lower.items()))
    groups=tuple(sorted({r.group for role in ('state_fit','state_cal','negative') for r in roles[role]}));charts=[]
    pairs=sorted(set((r.state,r.goal) for r in roles['transition_fit']))
    for state,goal in pairs:
        if state not in geom or goal not in geom:return _bad()
        f=[r for r in roles['transition_fit'] if (r.state,r.goal)==(state,goal)];c=[r for r in roles['transition_cal'] if (r.state,r.goal)==(state,goal)]
        if len(f)<2 or len(c)<2:continue
        charts.append(fit_chart(state,goal,f,c,width))
    return seal(Owner(expected_registry,width,gp,rp,lp,lb,threshold(sg),threshold(lg),groups,tuple(charts)))
def read(owner,registry,raw_frame,goal_cue,*,expected_owner,expected_registry,strict=True):
    try:verify(owner,registry,expected_owner,expected_registry)
    except ValueError:return Prediction('foreign_generation',None)
    return _read_verified(owner,registry,raw_frame,goal_cue,strict=strict)

def _read_verified(owner,registry,raw_frame,goal_cue,*,strict):
    try:b,g=numeric(frame(raw_frame),owner.width);q=point(goal_cue)
    except ValueError:return Prediction('foreign_generation',None)
    dead=set(owner.retired)
    if dead&set(owner.global_groups):return Prediction('uncertain',None)
    a,am,asup=classify(g,owner.geom);z,zm,zsup=classify(q,owner.lex)
    if not qualify(owner.state_gate,am,asup) or not qualify(owner.lex_gate,zm,zsup):return Prediction('uncertain',None)
    if strict:
        gg=scores(g,owner.geom);rr=scores(b,owner.raw);st={s for s,l,h in owner.lower if gg[s]>=l and rr[s]>=h}
        if st!={a}:return Prediction('uncertain',None)
    if a==z:return Prediction('same_state',None)
    chart=next((c for c in owner.charts if (c.state,c.goal)==(a,z)),None)
    if chart is None or dead&set(chart.groups):return Prediction('uncertain',None)
    actual=chart.predict(b);inv=dict(registry.rows);proof=tuple(sorted(inv[g] for g in set(owner.global_groups+chart.groups)))
    return Prediction('directed_candidate',tuple(map(float,actual)),proof)
