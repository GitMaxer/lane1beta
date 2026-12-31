"""Wave21E: monotone reserved geometry across canonical source revisions.

Combine the fixed reference lease with append-only orthogonal residual axes.
The 64D carrier, reference, block radii, and reserve bound are immutable.
Explicit current HKB witnesses permit only the uncovered source residual.
No recalibration of an already accepted direction, no native W writes.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,math
import numpy as np
from .context_reference_lease import ALL,check_source,source_guard
from .factor_frame import features,NAMES,SIMPLEX
from . import reserved_frame as reserve,expand_frame as growth
from .authority import issue,issued,current
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_ca3_source_gate.gate import require

@dataclass(frozen=True)
class RevisionReserve:
    initial:object
    references:tuple
    source_pin:str
    owner:str
    axes:tuple
    locations:tuple
    theta:tuple
    bound:float
    grown:tuple
    witnesses:tuple
    parent:str|None
    guards:tuple
    def digest(self):return sha256(json.dumps(dict(initial=self.initial.digest(),references=self.references,pin=self.source_pin,owner=self.owner,axes=self.axes,locations=self.locations,theta=self.theta,bound=self.bound,grown=[vars(g)for g in self.grown],witnesses=self.witnesses,parent=self.parent,guards=self.guards),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def valid(source,L):
    check_source(source);return type(L)is RevisionReserve and current(L,source,L.source_pin)and issued(L.initial)and source.owner.digest()==L.owner and source.axes==L.axes and source.locations==L.locations and source.model.topology==L.theta

def compile(source,visible,guards,seed,*,bound=4.):
    check_source(source);require(type(bound)in (float,int)and np.isfinite(bound)and bound>0,'predeclared reserve radius');g=source_guard(source,guards)
    initial=reserve.fit(source,visible,seed);refs=tuple(((x,y),tuple(map(float,np.mean([source.posterior((x,y,c))for c in range(3)],axis=0))))for x in range(3)for y in range(3))
    return issue(RevisionReserve(initial,refs,source.model.source_pin,source.owner.digest(),source.axes,source.locations,source.model.topology,float(bound),(),(),None,g))

def fields(source,L,key):
    require(key in ALL,'bounded typed tuple');x,y,c=key;q,d,k=SIMPLEX[x],SIMPLEX[y],SIMPLEX[c]
    p=np.asarray(source.posterior(key));require(p.shape==(3,)and np.isfinite(p).all()and np.all(p>=0)and abs(float(p.sum())-1)<1e-8,'finite current posterior')
    rel=p@SIMPLEX;delta=(p-np.asarray(dict(L.references)[key[:2]]))@SIMPLEX
    return dict(zip(NAMES,(q,d,k,rel,np.kron(q,d),np.kron(k,rel),delta),strict=True))

def _base(L):return L.initial.base.frame

def _carrier_axes(L):
    return np.concatenate([np.asarray(b.embedding)for b in _base(L).blocks]+[np.asarray(L.initial.base.radii).T,np.asarray(L.initial.radial)[:,None]]+[np.asarray(g.embedding)for g in L.grown],axis=1)

def _residuals(L,f):return {b.name:growth.residual(b,f[b.name])for b in _base(L).blocks}

def _remaining(L,f):
    r=_residuals(L,f)
    for g in L.grown:
        D=np.asarray(g.basis);r[g.name]=r[g.name]-D@(D.T@r[g.name])
    return r

def encode(source,L,key):
    require(valid(source,L),'stale current source reserve lease');initial=L.initial;f=fields(source,L,key);frame=_base(L);k=len(frame.blocks);z=np.zeros(64)
    for i,b in enumerate(frame.blocks):
        y=(f[b.name]-np.asarray(b.mean))@np.asarray(b.basis)/initial.base.bounds[i];n=float(np.linalg.norm(y))
        if n>1+1e-10:return 'unsupported_radius',None
        z+=(np.asarray(b.embedding)@y+np.asarray(initial.base.radii[i])*math.sqrt(max(0.,1-n*n)))/math.sqrt(k)
    residual=_residuals(L,f);signal=np.zeros(64);energy=0.
    for g in L.grown:
        D=np.asarray(g.basis);Q=np.asarray(g.embedding);c=D.T@residual[g.name];residual[g.name]=residual[g.name]-D@c
        if np.linalg.norm(c)<1e-10:continue
        a=c/L.bound;signal+=Q@a;energy+=float(a@a)
    if max(float(np.linalg.norm(v))for v in residual.values())>1e-9:return 'unsupported_residual',None
    if energy>1+1e-10:return 'unsupported_reserve_radius',None
    out=math.sqrt(1-initial.energy)*z+math.sqrt(initial.energy)*(signal+np.asarray(initial.radial)*math.sqrt(max(0.,1-energy)))
    require(abs(np.linalg.norm(out)-1)<1e-8,'same unit carrier and reserve energy');return 'encoded',out

def inverse(source,L,vector):
    require(valid(source,L),'stale current source reserve lease');x=np.asarray(vector,float);require(x.shape==(64,)and np.isfinite(x).all()and abs(np.linalg.norm(x)-1)<1e-8,'finite unit carrier');E=_carrier_axes(L);require(np.max(abs(E@(E.T@x)-x))<1e-8,'off-carrier energy')
    init=L.initial;e=init.energy;radial=float(np.asarray(init.radial)@x);e_res=radial*radial+sum(float(np.linalg.norm(np.asarray(g.embedding).T@x)**2)for g in L.grown);require(radial>=-1e-9 and abs(e_res-e)<1e-8,'invalid reserve energy')
    k=len(_base(L).blocks);out={}
    for i,b in enumerate(_base(L).blocks):
        c=np.asarray(b.embedding).T@x;r=float(np.asarray(init.base.radii[i])@x);require(r>=-1e-9 and abs(float(c@c)+r*r-(1-e)/k)<1e-8,'old block sphere energy')
        out[b.name]=np.asarray(b.mean)+np.asarray(b.basis)@c*(math.sqrt(k/(1-e))*init.base.bounds[i])
    for g in L.grown:out[g.name]+=np.asarray(g.basis)@(np.asarray(g.embedding).T@x)*(L.bound/math.sqrt(e))
    return out

def transition(old_source,new_source,L,guard,queries,seed):
    require(valid(old_source,L),'old lease exact source authority');check_source(new_source);require(new_source.axes==L.axes and new_source.locations==L.locations and new_source.model.topology==L.theta,'fixed qualified source topology')
    require(old_source.owner.digest()!=new_source.owner.digest() and not old_source.model.current(new_source.owner),'actual distinct source generation')
    gr=source_guard(new_source,guard);groups={};used=set();entities=set()
    require(type(queries)is tuple and len(queries)==3,'current independent fit witnesses')
    for c,Q in enumerate(queries):
        for r in observations(new_source.owner,Q,FACETS,'fit'):
            require(r.location==new_source.locations[c]and r.entity not in entities and not used.intersection(r.groups),'independent current co-witness');entities.add(r.entity);used.update(r.groups)
            x,y=(r.labels[FACETS.index(v)]for v in new_source.axes[:2]);groups.setdefault((x,y,c),[]).append((r.entity,r.pins))
    witnessed=tuple((k,tuple(v))for k,v in sorted(groups.items())if len(v)>=2);require(bool(witnessed),'no independent observed source facts')
    R=[_remaining(L,fields(new_source,L,k))for k,_ in witnessed];spec=[]
    for b in _base(L).blocks:
        A=np.asarray([r[b.name]for r in R]);_,s,V=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(s>max(1e-10,s[0]*1e-8)))if len(s) else 0
        if rank:spec.append((b.name,V[:rank].T))
    E=_carrier_axes(L);total=sum(D.shape[1]for _,D in spec);require(E.shape[1]+total<=64,'physical reserve exhausted');grown=list(L.grown)
    if total:
        A=np.random.default_rng(seed+7001+E.shape[1]).normal(size=(64,total));A-=E@(E.T@A);Q=np.linalg.qr(A)[0];require(np.max(abs(E.T@Q))<1e-9,'new physical axes orthogonal');offset=0
        for name,D in spec:
            rank=D.shape[1];grown.append(growth.Growth(name,tuple(map(tuple,D)),tuple(map(tuple,Q[:,offset:offset+rank]))));offset+=rank
    # Current witnesses only. Prior source-pin evidence remains in parent digest
    # and never masquerades as fresh post-revision authority.
    next_L=issue(RevisionReserve(L.initial,L.references,new_source.model.source_pin,new_source.owner.digest(),L.axes,L.locations,L.theta,L.bound,tuple(grown),witnessed,L.digest(),gr))
    protected=affected=new=0;worst=0.
    for key in ALL:
        a,old=encode(old_source,L,key);b,v=encode(new_source,next_L,key)
        if old is not None:
            require(v is not None,'old observed geometry cannot be lost in source revision')
            if np.array_equal(old_source.posterior(key),new_source.posterior(key)):
                require(np.array_equal(old,v),'protected old representation must remain byte-exact');protected+=1
            else:affected+=1
        elif v is not None:new+=1
        if v is not None:
            back=inverse(new_source,next_L,v);f=fields(new_source,next_L,key);worst=max(worst,max(float(np.max(abs(back[n]-f[n])))for n in back))
    require(worst<1e-8,'exact updated and grown feature inverse');require(all(encode(new_source,next_L,k)[1]is not None for k,_ in witnessed),'current witness outside preallocated radius')
    return next_L,dict(protected=protected,affected=affected,new=new,added_rank=total,old_rank=E.shape[1],new_rank=E.shape[1]+total,inverse_max=worst,witnessed=len(witnessed),theta_fixed=True)
