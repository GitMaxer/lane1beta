"""M60 immutable source-qualified grounded hierarchy.
Root evidence is conservatively global across root model selection.
Child local refinement CAL is separately scoped. Revocation of child-only
evidence yields explicit coarse fallback, never confirmed leaf.
Detached research owner, not native runtime.
"""
from dataclasses import dataclass,field,replace,astuple
import numpy as np
from .intervention_geometry import _pin,Prediction

def _point(v):
    if type(v)is not tuple or len(v) not in (64,256,512) or any(type(x) not in (int,float) or not np.isfinite(x) or abs(x)>1e6 for x in v):raise ValueError("bounded numeric point")
    return np.asarray(v,float)
from .blocked_child_permutation import qualify
from .latent_physical_domains import nearest
from .local_dendritic_intervention import unit

@dataclass(frozen=True)
class GroundingSample:
    group:str
    participant:str
    cue:tuple
    effect:tuple
    role:str
    root_index:int|None=None
    def digest(self):return _pin(('grounding-sample.v2',self.group,self.participant,self.cue,self.effect,self.role,self.root_index))

def sample(group,participant,cue,effect,role,root_index=None):
    if type(group)is not str or not group or type(participant)is not str or not participant or role not in ('root_fit','root_cal','child_cal','route_fit','route_cal','route_negative'):raise ValueError('bounded source metadata')
    x=_point(cue);y=_point(effect)
    if x.shape!=(64,) or y.ndim!=1 or len(y) not in (256,512):raise ValueError('numeric cue/effect')
    if root_index is not None and (type(root_index)is not int or root_index<0):raise ValueError('inferred root index')
    if role=='route_cal' and root_index is None or role=='route_negative' and root_index is not None:raise ValueError('calibration role and root assignment')
    return GroundingSample(group,participant,tuple(map(float,x)),tuple(map(float,y)),role,root_index)
@dataclass(frozen=True)
class SourceRegistry:
    source_pin:str
    rows:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('grounded-source-registry.v1',self.source_pin,self.rows))
    def current(self):return self._seal==self.digest()
def issue_registry(source_pin,rows):
    rows=tuple(rows)
    if type(source_pin)is not str or len(source_pin)!=64 or any(c not in '0123456789abcdef' for c in source_pin) or not rows or len(rows)>8192 or len({r.group for r in rows})!=len(rows):raise ValueError('unique externally observed sources')
    for r in rows:
        if type(r)is not GroundingSample or sample(r.group,r.participant,r.cue,r.effect,r.role,r.root_index)!=r:raise ValueError('canonical source')
    o=SourceRegistry(source_pin,tuple(sorted((r.group,r.digest()) for r in rows)));object.__setattr__(o,'_seal',o.digest());return o

@dataclass(frozen=True)
class Parent:
    identity:int
    route:tuple
    coarse:tuple
    root_sources:tuple
    route_sources:tuple
    children:tuple
    child_sources:tuple
    null_p:float|None
@dataclass(frozen=True)
class GroundedOwner:
    registry_pin:str
    width:int
    parents:tuple
    retired:tuple=()
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('grounded-hierarchy.v1',self.registry_pin,self.width,tuple(astuple(p) for p in self.parents),self.retired))
    def current(self):return self._seal==self.digest()
    def revoke(self,group,registry,*,expected_owner,expected_registry):
        _verified(self,registry,expected_owner,expected_registry)
        inv=dict(registry.rows)
        if group not in inv or group in self.retired:raise ValueError('unknown or already retired source')
        return _seal(replace(self,retired=tuple(sorted(self.retired+(group,)))))

def _seal(o):object.__setattr__(o,'_seal',o.digest());return o
def _verified(o,r,op,rp):
    if type(o)is not GroundedOwner or not o.current() or o.digest()!=op or type(r)is not SourceRegistry or not r.current() or r.digest()!=rp or o.registry_pin!=rp:raise ValueError('trusted current owner and source registry')

def build(registry,roots,root_evidence,*,expected_registry,seed):
    """roots: iterable of (root index, root-FIT rows, local child CAL,
    route FIT rows), root_evidence ALL physical selection FIT/CAL.
    Numeric route prototypes are learned, never accepted as caller claims.
    Parent identity is arbitrary discovered index, not external action ID.
    """
    if type(registry)is not SourceRegistry or not registry.current() or registry.digest()!=expected_registry:raise ValueError('current registry')
    inventory=dict(registry.rows);roots=tuple(roots);root_evidence=tuple(root_evidence)
    def checked(rows,roles):
        rows=tuple(rows)
        if not rows or any(type(r)is not GroundingSample or r.role not in roles or inventory.get(r.group)!=r.digest() for r in rows) or len({r.group for r in rows})!=len(rows):raise ValueError('current canonical evidence role')
        return rows
    root_evidence=checked(root_evidence,('root_fit','root_cal'))
    if len({r.participant for r in root_evidence if r.role=='root_fit'}&{r.participant for r in root_evidence if r.role=='root_cal'}):raise ValueError('participant split overlap')
    root_groups={r.group for r in root_evidence};root_part={r.participant for r in root_evidence}
    if not roots or len({i for i,*_ in roots})!=len(roots):raise ValueError('unique roots')
    parents=[];child_all=set();route_all=set();child_participants=set();route_participants=set();fit_all=set();width=len(root_evidence[0].effect)
    for i,f,c,rf in roots:
        f=checked(f,('root_fit',));c=checked(c,('child_cal',)) if c else ();rf=checked(rf,('route_fit',))
        if not {r.group for r in f}<=root_groups or fit_all&{r.group for r in f} or child_all&{r.group for r in c} or route_all&{r.group for r in rf}:raise ValueError('disjoint parent evidence')
        fp={r.participant for r in f};cp={r.participant for r in c};rp={r.participant for r in rf}
        if root_part&cp or root_part&rp or cp&rp or child_participants&rp or route_participants&cp:raise ValueError('independent source participants')
        child_participants.update(cp);route_participants.update(rp);fit_all.update(r.group for r in f);child_all.update(r.group for r in c);route_all.update(r.group for r in rf)
        if any(len(r.effect)!=width or r.root_index not in (None,i) for r in f+c+rf):raise ValueError('shared effect space and pinned inferred partition')
        x=np.stack([r.cue for r in f]);y=np.stack([r.effect for r in f]);q=np.stack([r.cue for r in c]) if c else np.empty((0,64));z=np.stack([r.effect for r in c]) if c else np.empty((0,width))
        base,ch,_,pnull,_=qualify(x,y,q,z,[r.participant for r in f],seed+i*100)
        route=tuple(map(float,unit(np.mean([r.cue for r in rf],axis=0))))
        children=() if ch is None else tuple((tuple(map(float,v)),tuple(map(float,w))) for v,w in zip(ch['centers'],ch['fields']))
        parents.append(Parent(i,route,tuple(map(float,base)),tuple(sorted(root_groups)),tuple(sorted(r.group for r in rf)),children,tuple(sorted(r.group for r in c)) if ch is not None else (),pnull))
    if fit_all!={r.group for r in root_evidence if r.role=='root_fit'}:raise ValueError('complete parent partition required')
    return _seal(GroundedOwner(expected_registry,width,tuple(sorted(parents,key=lambda p:p.identity))))
def read(owner,registry,cue,*,expected_owner,expected_registry):
    try:_verified(owner,registry,expected_owner,expected_registry);x=_point(cue)
    except ValueError:return Prediction('foreign_generation',None)
    if x.shape!=(64,) or np.linalg.norm(x)<1e-12:return Prediction('uncertain',None)
    dead=set(owner.retired);inv=dict(registry.rows)
    # A revoked competing route invalidates routing globally rather than
    # silently selecting another parent. Root model evidence is global.
    if any(dead&set(p.root_sources+p.route_sources) for p in owner.parents):return Prediction('uncertain',None)
    p,_,_=_route_details(owner,x)
    route_sources=tuple(g for v in owner.parents for g in v.route_sources)
    deps=set(p.root_sources+route_sources)
    if not p.children or dead&set(p.child_sources):return Prediction('coarse_candidate',p.coarse,tuple(sorted(inv[g] for g in deps)))
    j=int(nearest(unit(x)[None,:],np.asarray([v[0] for v in p.children]))[0]);deps.update(p.child_sources)
    return Prediction('grounded_candidate',p.children[j][1],tuple(sorted(inv[g] for g in deps)))

@dataclass(frozen=True)
class SupportPlan:
    owner_pin:str
    registry_pin:str
    calibration:tuple
    support:tuple
    gate:tuple|None
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(("grounded-support-plan.v1",self.owner_pin,self.registry_pin,self.calibration,self.support,self.gate))
    def current(self):return self._seal==self.digest()

def _route_details(owner,cue):
    x=unit(cue);roots=owner.parents;sim=np.asarray([np.asarray(p.route)@x for p in roots]);ix=np.argsort(sim)[::-1];p=roots[int(ix[0])]
    margin=float(sim[ix[0]]-sim[ix[1]]) if len(ix)>1 else 0.
    if not p.children or set(owner.retired)&set(p.child_sources):return p,0,margin
    j=int(nearest(x[None,:],np.asarray([v[0] for v in p.children]))[0]);cs=np.stack([unit(v[0]) for v in p.children])@x
    margin=min(margin,float(cs[j]-max(cs[t] for t in range(len(cs)) if t!=j)))
    return p,j,margin

def _support_score(support,p,j,cue):
    rows=dict(support).get((p.identity,j),())
    return float(np.max(np.asarray(rows)@unit(cue))) if rows else -1.

def qualify_support(owner,registry,source_rows,*,expected_owner,expected_registry):
    from .numeric_leaf_support import threshold
    from .cue_grounded_refinement import relmse
    _verified(owner,registry,expected_owner,expected_registry)
    inventory=dict(registry.rows);rows=tuple(source_rows)
    if len({r.group for r in rows})!=len(rows) or any(type(r)is not GroundingSample or inventory.get(r.group)!=r.digest() for r in rows):raise ValueError("canonical evidence")
    # Require the complete active registry to prevent cherry-picking CAL.
    if set(r.group for r in rows)!=set(inventory)-set(owner.retired):raise ValueError("complete active evidence")
    model_groups={g for p in owner.parents for g in p.root_sources+p.route_sources+p.child_sources}
    if set(owner.retired)&{g for p in owner.parents for g in p.root_sources+p.route_sources}:raise ValueError("revoked global model")
    fit={r.group:r for r in rows if r.group in model_groups and r.role=="root_fit"}
    cal=tuple(r for r in rows if r.role in ("route_cal","route_negative"))
    if not cal or not any(r.role=="route_negative" for r in cal) or {r.participant for r in cal}&{r.participant for r in rows if r.group in model_groups}:raise ValueError("independent positive and negative CAL")
    supports={}
    for p in owner.parents:
        for r in fit.values():
            if r.root_index!=p.identity:continue
            j=int(nearest(unit(r.cue)[None,:],np.asarray([v[0] for v in p.children]))[0]) if p.children and not set(owner.retired)&set(p.child_sources) else 0
            supports.setdefault((p.identity,j),[]).append(tuple(map(float,unit(r.cue))))
    support=tuple(sorted((key,tuple(v)) for key,v in supports.items()))
    if not support:raise ValueError("root FIT assignment required")
    records=[]
    for r in cal:
        p,j,margin=_route_details(owner,r.cue);ok=r.role=="route_cal" and r.root_index==p.identity
        if ok and p.children and not set(owner.retired)&set(p.child_sources):
            ok=int(np.argmin([relmse(np.asarray(v[1]),np.asarray(r.effect)) for v in p.children]))==j
        records.append((margin,_support_score(support,p,j,r.cue),int(ok)))
    gate=threshold(records)
    plan=SupportPlan(expected_owner,expected_registry,tuple(sorted(r.group for r in cal)),support,gate)
    object.__setattr__(plan,"_seal",plan.digest());return plan

def read_qualified(owner,registry,plan,cue,*,expected_owner,expected_registry,expected_plan):
    from .numeric_leaf_support import qualify as support_qualify
    try:
        _verified(owner,registry,expected_owner,expected_registry)
        if type(plan)is not SupportPlan or not plan.current() or plan.digest()!=expected_plan or plan.owner_pin!=expected_owner or plan.registry_pin!=expected_registry:raise ValueError("current plan")
        x=_point(cue)
    except ValueError:return Prediction("foreign_generation",None)
    if x.shape!=(64,) or np.linalg.norm(x)<1e-12:return Prediction("uncertain",None)
    raw=read(owner,registry,cue,expected_owner=expected_owner,expected_registry=expected_registry)
    if raw.vector is None:return raw
    p,j,margin=_route_details(owner,x)
    if not support_qualify(plan.gate,margin,_support_score(plan.support,p,j,x)):return Prediction("uncertain",None)
    # Global CAL threshold depends on all active child and support geometry;
    # all such dependency groups are conservatively included in its proof.
    dead=set(owner.retired);inv=dict(registry.rows);model_groups={g for q in owner.parents for g in q.root_sources+q.route_sources+(q.child_sources if not dead&set(q.child_sources) else ())}
    proof=tuple(sorted(inv[g] for g in model_groups|set(plan.calibration)))
    return Prediction("qualified_"+raw.status,raw.vector,proof)
