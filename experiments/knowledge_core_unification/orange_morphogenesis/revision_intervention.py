"""M22: source-separated geometry and lexical binding; local COW revisions.
Research owner detached from shared ExperienceCore. Geometry is acquired from
unlabeled pre/post pairs; alias bindings have disjoint evidence. Revoking a
geometry source conservatively retires its dependent axis and all aliases,
without touching unrelated axes or numeric predictions. Owner pin is external.
"""
from dataclasses import dataclass,replace,field
import numpy as np
from .intervention_geometry import _pin,_point,_key,_unit,_match,Observation,Prediction

@dataclass(frozen=True)
class Pair:
    group:str
    before:tuple
    after:tuple
    def __post_init__(self):
        if type(self.group) is not str or not self.group or len(self.group)>128:raise ValueError('source group')
        if _point(self.before).shape!=_point(self.after).shape:raise ValueError('width mismatch')
    def delta(self):return _point(self.after)-_point(self.before)
    def digest(self):return _pin(('pair.v1',self.group,self.before,self.after))

@dataclass(frozen=True)
class Axis:
    direction:tuple
    evidence:tuple
    @property
    def identity(self):return _pin(('axis.v1',self.direction,self.evidence))

@dataclass(frozen=True)
class Alias:
    key:tuple
    axis:str
    sign:int
    magnitude:float
    evidence:tuple

@dataclass(frozen=True)
class Owner:
    width:int
    axes:tuple=()
    aliases:tuple=()
    inventory:tuple=()
    retired:tuple=()
    epoch:int=0
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.width) is not int or self.width not in (256,512):raise ValueError('owner width')
        if self.epoch==0 and not (self.axes or self.aliases or self.inventory or self.retired):object.__setattr__(self,'_seal',self.digest())
    def current(self):return self._seal==self.digest()
    def digest(self):
        return _pin(('intervention-owner.v1',self.width,self.epoch,
                     tuple((a.direction,a.evidence) for a in self.axes),
                     tuple((a.key,a.axis,a.sign,a.magnitude,a.evidence) for a in self.aliases),
                     self.inventory,self.retired))
    def _verify(self,expected):
        if not self.current() or expected!=self.digest():raise ValueError('stale or foreign owner')
    def _append(self,rows,kind):
        if len(rows)>4096 or any(type(r) is not kind or len(r.before)!=self.width for r in rows):raise ValueError('bounded same-width evidence')
        groups={g for g,p in self.inventory};new=[(r.group,r.digest()) for r in rows]
        if len({g for g,p in new})!=len(new) or any(g in groups for g,p in new):raise ValueError('independent source inventory')
        return tuple(sorted(self.inventory+tuple(new)))
    def active_axes(self):
        retired=set(self.retired)
        return tuple(a for a in self.axes if not retired.intersection(a.evidence))
    def active_aliases(self):
        ids={a.identity for a in self.active_axes()};retired=set(self.retired)
        return tuple(a for a in self.aliases if a.axis in ids and not retired.intersection(a.evidence))
    def acquire(self,fit,cal,*,expected_digest):
        self._verify(expected_digest);fr,cr=tuple(fit),tuple(cal)
        if len(fr)<3 or len(cr)<3:raise ValueError('independent geometry fit/cal')
        inventory=self._append(fr+cr,Pair)
        fixed=self.active_axes();directions=[np.asarray(a.direction) for a in fixed]
        data=[_unit(r.delta())[0] for r in fr];clusters=[]
        for i,u in enumerate(data):
            if u is None or any(abs(u@a)>.75 for a in directions):continue
            hit=[j for j,c in enumerate(clusters) if all(abs(float(u@data[k]))>=.8 for k in c)]
            if len(hit)==1:clusters[hit[0]].append(i)
            elif not hit:clusters.append([i])
        proposals=[];support=[]
        for c in clusters:
            if len(c)<3:continue
            u=data[c[0]];a,_=_unit(sum((np.sign(u@data[i])*data[i] for i in c),np.zeros(self.width)))
            if a is not None and not any(abs(a@v)>.75 for v in directions):
                proposals.append(a);support.append(c)
        checks=[[] for _ in proposals]
        combined=directions+proposals
        for r in cr:
            u,_=_unit(r.delta());q=_match(u,combined,.93,.1)
            if q is not None and q[0]>=len(fixed):checks[q[0]-len(fixed)].append(r.digest())
        axes=list(self.axes)
        for a,c,cal_pins in zip(proposals,support,checks):
            if len(cal_pins)<3:continue
            if any(abs(a@np.asarray(old.direction))>.75 for old in axes if old in fixed):continue
            if any(abs(a@np.asarray(old.direction))>.75 for old in axes[len(self.axes):]):continue
            pins=tuple(sorted([fr[i].digest() for i in c]+cal_pins))
            axes.append(Axis(tuple(map(float,a)),pins))
        return _issue(replace(self,axes=tuple(axes),inventory=inventory,epoch=self.epoch+1))
    def bind(self,key,fit,cal,*,expected_digest,correction=False):
        self._verify(expected_digest);_key(key);fr,cr=tuple(fit),tuple(cal)
        if type(correction) is not bool or len(fr)<3 or len(cr)<3:raise ValueError('independent alias fit/cal')
        if any(type(r) is not Observation or r.key!=key for r in fr+cr):raise ValueError('alias source mismatch')
        inventory=self._append(fr+cr,Observation)
        existing=tuple(a for a in self.aliases if a.key==key)
        if existing and not correction:raise ValueError('explicit correction required')
        aliases=[a for a in self.aliases if a.key!=key]
        axes=self.active_axes();directions=[np.asarray(a.direction) for a in axes]
        actions=[_unit(r.delta()) for r in fr+cr]
        matches=[_match(u,directions,.93,.1) for u,n in actions]
        if matches[0] is not None and all(m==matches[0] for m in matches):
            i,s=matches[0];mag=float(np.median([n for u,n in actions[:len(fr)]]))
            vals=np.asarray([r.delta() for r in cr]);mean=vals.mean(axis=0)
            noise_mean=float(((vals-mean)**2).sum()/(len(vals)*(len(vals)-1)))
            bias2=float(((mean-s*mag*directions[i])**2).sum())-noise_mean
            if max(bias2,0.)<=(.12*mag)**2 and all(abs(n-mag)<=.15*mag for u,n in actions[len(fr):]):
                aliases.append(Alias(key,axes[i].identity,s,mag,tuple(sorted(r.digest() for r in fr+cr))))
        return _issue(replace(self,aliases=tuple(sorted(aliases,key=lambda a:a.key)),inventory=inventory,epoch=self.epoch+1))
    def revoke(self,group,*,expected_digest):
        self._verify(expected_digest);p=dict(self.inventory).get(group)
        if p is None or p in self.retired:raise ValueError('unknown/dead evidence group')
        return _issue(replace(self,retired=tuple(sorted(self.retired+(p,))),epoch=self.epoch+1))
    def predict(self,keys,*,expected_digest):
        if not self.current() or self.digest()!=expected_digest:return Prediction('foreign_generation',None)
        if type(keys) is not tuple or not 1<=len(keys)<=8:raise ValueError('composition budget')
        for k in keys:_key(k)
        aliases={a.key:a for a in self.active_aliases()};axes={a.identity:a for a in self.active_axes()}
        if any(k not in aliases for k in keys):return Prediction('unknown',None)
        value=np.zeros(self.width);pins=set()
        for k in keys:
            a=aliases[k];axis=axes[a.axis];value+=np.asarray(axis.direction)*a.sign*a.magnitude;pins.update(axis.evidence+a.evidence)
        return Prediction('candidate',tuple(map(float,value)),tuple(sorted(pins)))


def _issue(owner):
    """Derived owner issued only by validated transition, not public replace."""
    object.__setattr__(owner,"_seal",owner.digest());return owner
