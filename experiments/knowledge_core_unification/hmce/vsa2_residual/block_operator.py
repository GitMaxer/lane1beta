"""Learn copy structure on typed blocks, then independently qualify mutable context payloads.

Detached 4x64 native-feature prototype. The slot inventory is supplied by the
caller; this module does not parse roles or authenticate observations.
"""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import (
    canonical,vector,freeze,hashparts,name
)

WIDTH=256
BLOCKS=4
SLOT=64
TOL=1e-8
SCHEMA='hmce2.authored-mention-slots.v1'
SPAN_SCHEMA='hmce2.authored-ordered-span-slots.v1'
ROLE_SCHEMA='hmce2.semantic-role-slots.v1'


def require_schema(schema,expected=None):
    if (type(schema) is not str or schema not in (SCHEMA,SPAN_SCHEMA,ROLE_SCHEMA)
            or (expected is not None and schema!=expected)):
        raise ValueError('explicit compatible mention-slot schema required')


def blocks(x):return np.asarray(x).reshape(BLOCKS,SLOT)


@dataclass(frozen=True)
class BlockTheta:
    role:str
    assignment:tuple
    groups:tuple
    sources:tuple
    cue_pins:tuple
    schema:str=SCHEMA

    def __post_init__(self):
        name(self.role);require_schema(self.schema)
        a=tuple(self.assignment)
        if len(a)!=BLOCKS or any(type(i) is not int or not -1<=i<BLOCKS for i in a):
            raise ValueError('copy mapping must be block indices or -1')
        mapped=[i for i in a if i>=0]
        if not mapped or len(set(mapped))!=len(mapped):
            raise ValueError('nonempty injective copy assignment required')
        object.__setattr__(self,'assignment',a)
        for field in ('groups','sources','cue_pins'):
            vals=tuple(getattr(self,field))
            if len(vals)!=len(set(vals)):raise ValueError('duplicate calibration receipt')
            for v in vals:name(v)
            object.__setattr__(self,field,tuple(sorted(vals)))
        if not len(self.groups)==len(self.sources)==len(self.cue_pins) or len(self.groups)<16:
            raise ValueError('independent basis evidence required')

    @property
    def missing(self):return tuple(j for j,i in enumerate(self.assignment) if i<0)
    @property
    def unused(self):return tuple(i for i in range(BLOCKS) if i not in self.assignment)
    @property
    def pin(self):
        return hashparts('hmce2.block-theta.v1',self.schema,self.role,self.assignment,
                         self.groups,self.sources,self.cue_pins)
    @property
    def complete(self):return not self.missing


def matches(theta,p):
    x=blocks(p.x);y=blocks(p.y)
    return all(np.max(abs(x[i]-y[j]))<=TOL for j,i in enumerate(theta.assignment) if i>=0)


def learn_block_theta(fit_pairs,selection_pairs,role,*,schema):
    """Infer exact copies from variable paired blocks, not a supplied swap."""
    name(role);require_schema(schema)
    if (type(fit_pairs) not in (list,tuple) or type(selection_pairs) not in (list,tuple)
            or not 8<=len(fit_pairs)<=4096 or not 8<=len(selection_pairs)<=4096):
        raise ValueError('bounded fit/selection rows required')
    fit=tuple(canonical(p,WIDTH) for p in fit_pairs)
    sel=tuple(canonical(p,WIDTH) for p in selection_pairs)
    allrows=fit+sel
    if any(p.role!=role for p in allrows):raise ValueError('wrong relation')
    groups=tuple(p.group for p in allrows);sources=tuple(p.source for p in allrows)
    cues=tuple(p.cue_pin for p in allrows)
    if any(len(set(xs))!=len(allrows) for xs in (groups,sources,cues)):
        raise ValueError('fit/selection source/group/cue leakage')
    # A template-specific constant cannot qualify as a general copied slot.
    # Ask for independently declared context diversity in both folds.
    if min(len({p.context for p in fit}),len({p.context for p in sel}))<2:return None
    x=np.stack([blocks(p.x) for p in fit]);y=np.stack([blocks(p.y) for p in fit])
    varied=np.max(abs(x-x[:1]),axis=(0,2))>TOL
    assignment=[]
    for j in range(BLOCKS):
        candidates=[i for i in range(BLOCKS) if varied[i] and
                    np.max(abs(x[:,i]-y[:,j]))<=TOL]
        if len(candidates)>1:return None
        assignment.append(candidates[0] if candidates else -1)
    if not any(i>=0 for i in assignment):return None
    try:t=BlockTheta(role,tuple(assignment),groups,sources,cues,schema)
    except ValueError:return None
    return t if all(matches(t,p) for p in sel) else None


@dataclass(frozen=True,eq=False)
class BlockCertificate:
    memory_pin:str
    theta_pin:str
    context_key:str
    prototype:np.ndarray
    support:int
    validation_support:int
    execution_permitted:bool=False


@dataclass(frozen=True,eq=False)
class BlockRead:
    status:str
    vector:np.ndarray|None
    theta_pin:str
    memory_pin:str
    support:int
    cue_origin:str
    execution_permitted:bool=False

    @property
    def witnessed(self):return None


class BlockMemory:
    """M qualifies a copy law or fills non-copy blocks by current source context.

    Complete copy maps may transfer under a fixed supplied block schema after
    independent multi-context qualification. Partial maps require exact
    source-context key evidence for the missing target blocks. Labels are
    declared experiment receipts, not factual trust. One writer, bounded.
    """
    def __init__(self,theta):
        if type(theta) is not BlockTheta:raise TypeError('exact BlockTheta')
        self._theta=theta
        self._active={}
        self._revoked=set()
        self._journal={}
        self._cert={}
        self._latest={}
        self._groups={}
        self._sources={}
        self._fit_cues=set()
        self._valid_groups=set()
        self._valid_sources=set()
        self._valid_cues=set()

    @property
    def theta(self):return self._theta

    def _key(self,x):
        q=vector(x,WIDTH)
        return 'structural' if self.theta.complete else hashparts(
            'hmce2.block-source.v1',self.theta.pin,blocks(q)[list(self.theta.unused)])

    def pin(self,key):
        active=tuple(sorted(self._active.get(key,())))
        revoked=tuple(sorted(p for p in self._revoked if self._key(self._journal[p].x)==key))
        return hashparts('hmce2.block-memory.v1',self.theta.pin,key,active,revoked)

    def acquire(self,pair,*,schema):
        require_schema(schema,self.theta.schema)
        p=canonical(pair,WIDTH)
        if len(self._journal)>=4096 or p.role!=self.theta.role:return None
        if (p.group in self.theta.groups or p.source in self.theta.sources or
                p.cue_pin in self.theta.cue_pins or p.group in self._valid_groups or
                p.source in self._valid_sources or p.cue_pin in self._valid_cues):return None
        key=self._key(p.x);old=self._latest.get(p.source)
        if old is not None:
            op=self._journal[old]
            if old not in self._revoked or p.revision<=op.revision or p.group!=op.group:return None
        if self._groups.get(p.group,p.source)!=p.source or self._sources.get(p.source,p.group)!=p.group:return None
        if p.pin in self._journal or any(self._journal[q].cue_pin==p.cue_pin for q in self._active.get(key,())):
            return None
        self._journal[p.pin]=p
        self._groups[p.group]=p.source;self._sources[p.source]=p.group
        self._latest[p.source]=p.pin;self._fit_cues.add(p.cue_pin)
        self._active.setdefault(key,set()).add(p.pin)
        self._cert.pop(key,None)
        return p.pin

    def revoke(self,pin):
        if pin not in self._journal or pin in self._revoked:return False
        key=self._key(self._journal[pin].x)
        self._active[key].remove(pin);self._revoked.add(pin)
        self._cert.pop(key,None)
        return True

    def _render(self,x,proto):
        q=blocks(x);out=np.array(proto,copy=True)
        for j,i in enumerate(self.theta.assignment):
            if i>=0:out[j]=q[i]
        return freeze(out.ravel())

    def certify(self,pairs,*,schema):
        require_schema(schema,self.theta.schema)
        if type(pairs) not in (tuple,list) or not 2<=len(pairs)<=4096:
            raise ValueError('bounded validation rows')
        rows=tuple(canonical(p,WIDTH) for p in pairs)
        groups={p.group for p in rows};sources={p.source for p in rows};cues={p.cue_pin for p in rows}
        if (any(p.role!=self.theta.role for p in rows)
                or len(groups)!=len(rows) or len(sources)!=len(rows) or len(cues)!=len(rows)
                or groups&(set(self.theta.groups)|set(self._groups))
                or sources&(set(self.theta.sources)|set(self._sources))
                or cues&(set(self.theta.cue_pins)|self._fit_cues)):
            raise ValueError('validation source/group/cue leakage or role mismatch')
        self._valid_groups.update(groups);self._valid_sources.update(sources);self._valid_cues.update(cues)
        allkeys=sorted({self._key(p.x) for p in rows})
        admitted=[]
        for key in allkeys:
            self._cert.pop(key,None)
            fit=[self._journal[p] for p in sorted(self._active.get(key,()))]
            val=[p for p in rows if self._key(p.x)==key]
            if self.theta.complete:
                if min(len(fit),len(val))<8 or min(len({p.context for p in fit}),len({p.context for p in val}))<2:
                    continue
            elif min(len(fit),len(val))<2:continue
            if not all(matches(self.theta,p) for p in fit+val):continue
            proto=np.zeros((BLOCKS,SLOT))
            if self.theta.missing:
                # Missing outputs must have a consistent context-specific
                # prototype on all current pairs. Do not average conflict.
                target=np.stack([blocks(p.y) for p in fit])
                for j in self.theta.missing:proto[j]=target[0,j]
            # Require all recorded and held target vectors at this context,
            # including numerical copy blocks, to match the reconstructed value.
            if not all(np.max(abs(self._render(p.x,proto)-p.y))<=TOL for p in fit+val):continue
            c=BlockCertificate(self.pin(key),self.theta.pin,key,freeze(proto),len(fit),len(val))
            self._cert[key]=c;admitted.append(key)
        return tuple(admitted)

    def read(self,x,*,schema,cue_origin='observed'):
        require_schema(schema,self.theta.schema)
        if cue_origin not in ('observed','inferred'):raise ValueError('cue origin')
        q=vector(x,WIDTH);key=self._key(q);pin=self.pin(key);c=self._cert.get(key)
        if c is None or c.memory_pin!=pin or c.theta_pin!=self.theta.pin:
            return BlockRead('unqualified_context',None,self.theta.pin,pin,0,cue_origin)
        return BlockRead('inferred',self._render(q,c.prototype),self.theta.pin,pin,c.support,cue_origin)
