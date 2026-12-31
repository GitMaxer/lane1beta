"""Learned convex two-facet operators from actual HKB source-qualified pairs.

A learned output may combine two *simultaneously observed* input fields, not
mixed interpretations whose joint is absent. Fit selects source+permutation
and mixture weight; independent CAL binds the rule before held. The operator
acts on shared dense tangent state via sparse 2x2 blocks, no target IDs.
It cannot invert nonbijective mixtures, certify a fact, or write experience.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,field
from hashlib import sha256
from itertools import permutations
import numpy as np
from ..hkb.contract import encode,require,name,integer
from ..hkb.body import _id
from ..hkb.relations import _facts
from .memory import _T,_CENTER
from .trajectory import tangent_basis,components

_PERMS=tuple(permutations(range(3)))
_T2=_T[:3,:2]
def _perm_matrix(perm):
    p=np.zeros((3,3));p[list(perm),np.arange(3)]=1.
    return p
_P=np.asarray([_perm_matrix(p) for p in _PERMS])
_R=np.asarray([_T2.T@p@_T2 for p in _P])

@dataclass(frozen=True)
class Term:
    source:int
    permutation:int
    weight:float
@dataclass(frozen=True)
class Coupling:
    target:int
    terms:tuple
    fit_mse:float
    cal_max:float
    single_cal_max:float
    qualified:bool

def _array(rows,axes,side):
    return np.asarray([[dict(getattr(r,side))[i] for i in axes] for r in rows],dtype=float)

def _pred(x,axes):
    # N x candidates x 3; candidate index = axis index * 6 + perm.
    return np.einsum("pij,naj->napi",_P,x).reshape(len(x),len(axes)*6,3)

def _pred_terms(x,axes,terms):
    out=np.zeros((len(x),3));index={i:k for k,i in enumerate(axes)}
    for t in terms:out+=t.weight*np.einsum("ij,nj->ni",_P[t.permutation],x[:,index[t.source]])
    return out

def _fit_output(x,y,calx,caly,axes,target,*,max_terms=2,threshold=1e-8):
    candidates=_pred(x,axes).transpose(1,0,2).reshape(len(axes)*6,-1);yf=y.ravel()
    norm=np.sum(candidates*candidates,axis=1)
    dot=candidates@yf;ynorm=yf@yf
    errors=np.maximum(0,(norm-2*dot+ynorm)/len(yf))
    k=int(np.argmin(errors))
    def term(idx,weight):return Term(int(axes[idx//6]),int(idx%6),float(weight))
    single=(term(k,1.),);selected=single;best=float(errors[k])
    if max_terms==2:
        gram=candidates@candidates.T
        n=len(candidates)
        # alpha * u + (1-alpha) * v. Solve each segment exactly on FIT.
        # Distinct source facets only; upper triangular prevents duplicates.
        den=norm[:,None]+norm[None,:]-2*gram
        num=(dot[:,None]-dot[None,:])-(gram-norm[None,:])
        alpha=np.divide(num,den,out=np.zeros_like(den),where=den>1e-14)
        alpha=np.clip(alpha,0,1)
        pairerr=(ynorm-2*(alpha*dot[:,None]+(1-alpha)*dot[None,:])+
                 alpha**2*norm[:,None]+(1-alpha)**2*norm[None,:]+2*alpha*(1-alpha)*gram)/len(yf)
        legal=(np.arange(n)[:,None]//6!=np.arange(n)[None,:]//6)&(np.arange(n)[:,None]<np.arange(n)[None,:])
        pairerr=np.where(legal,pairerr,np.inf)
        i,j=np.unravel_index(np.argmin(pairerr),pairerr.shape)
        err=float(max(0,pairerr[i,j]))
        # Strict improvement avoids pretending an exact single source is a pair.
        if err<best-1e-12 and 1e-8<alpha[i,j]<1-1e-8:
            selected=(term(i,alpha[i,j]),term(j,1-alpha[i,j]));best=err
    actual=_pred_terms(x,axes,selected)
    fit=float(np.mean((actual-y)**2))
    cal=float(np.max(np.abs(_pred_terms(calx,axes,selected)-caly)))
    scall=float(np.max(np.abs(_pred_terms(calx,axes,single)-caly)))
    # Exact-law toy fixture gate is frozen before held. General noisy learning
    # requires a new calibrated threshold/protocol, not silent relaxation.
    accepted=cal<=threshold and (len(selected)==1 or cal+1e-9<scall)
    return Coupling(target,selected,fit,cal,scall,accepted)

@dataclass(frozen=True)
class Operator:
    name:str
    axes:tuple
    outputs:tuple
    fit_count:int
    cal_count:int
    @property
    def qualified(self):return bool(self.outputs) and all(c.qualified for c in self.outputs)

@dataclass(frozen=True)
class CoupledProgram:
    calibration:object
    epoch:int
    location:tuple
    operators:tuple
    groups:tuple
    proof:str
    digest:str
    _binding:tuple=field(repr=False,compare=False)
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def current(self):
        try:
            owner,atlas,epoch=self._binding
            if (self.calibration._owner is not owner or self.calibration._atlas is not atlas
                or type(self.epoch)is not int or self.epoch!=epoch or atlas.epoch!=epoch):return False
            atlas._check(owner)
            return self.content_current()
        except (AttributeError,TypeError,ValueError):return False
    def packed(self):
        return encode(["hkb.tangent-coupling.v1",self.location,[asdict(o) for o in self.operators],
                       self.groups,self.proof])
    def content_current(self):return self._seal==self.digest and self.digest==sha256(self.packed()).hexdigest()

def freeze(calibration,location,operators,*,max_terms=2,shuffle_seed=None):
    """Actual Atlas corroboration; labels supervised only on FIT/CAL witnesses."""
    require(type(location)is tuple and len(location)==3,"location")
    location=(name(location[0]),name(location[1]),integer(location[2]))
    require(type(operators)is tuple and 0<len(operators)<=32 and len(set(operators))==len(operators)
            and all(name(p) in calibration.roles for p in operators),"declared operators")
    require(type(max_terms)is int and max_terms in (1,2),"one/two source budget")
    epoch=calibration._atlas.epoch;facts,pins=_facts(calibration,location,operators)
    group_owner={};entity_owner={};rows={op:{"fit":[],"validate":[]} for op in operators}
    for r,gs in facts:
        entries=calibration._members_of(calibration._atlas.event(calibration._owner,_id(r.scope,r.event)))
        require(r.partition in ("fit","validate") and r.present
                and all((v.before,v.after,v.before_levels,v.after_levels)==
                        (r.before,r.after,r.before_levels,r.after_levels) for _,v in entries),
                "disputed calibration")
        # Conservative independent one-event groups; never duplicate same source
        # under another event/group name knowingly. Actual raw independence is
        # caller-declared, not externally authenticated.
        for g in gs:require(group_owner.setdefault(g,r.event)==r.event,"group reused across events")
        for who in (r.left,r.right):require(entity_owner.setdefault(who,r.partition)==r.partition,"identity overlap")
        rows[r.predicate][r.partition].append(r)
    learned=[]
    rng=np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for op in sorted(operators):
        fit,cal=(rows[op][s] for s in ("fit","validate"))
        require(len(fit)>=12 and len(cal)>=6,"insufficient independent event groups")
        axes=tuple(i for i,_ in fit[0].before);out=tuple(i for i,_ in fit[0].after)
        require(0<len(axes)<=64 and 0<len(out)<=64 and
                all(tuple(i for i,_ in row.before)==axes and tuple(i for i,_ in row.after)==out for row in fit+cal),
                "fixed observed support required for calibration")
        x,y,cx,cy=_array(fit,axes,"before"),_array(fit,out,"after"),_array(cal,axes,"before"),_array(cal,out,"after")
        if rng is not None:
            y=y[rng.permutation(len(y))]
        couplings=tuple(_fit_output(x,y[:,j],cx,cy[:,j],axes,i,max_terms=max_terms) for j,i in enumerate(out))
        learned.append(Operator(op,axes,couplings,len(fit),len(cal)))
    proof=sha256(encode([calibration._owner.namespace,pins])).hexdigest()
    binding=(calibration._owner,calibration._atlas,epoch)
    p=CoupledProgram(calibration,epoch,location,tuple(learned),tuple(sorted(group_owner)),proof,"",binding)
    q=CoupledProgram(calibration,epoch,location,p.operators,p.groups,proof,sha256(p.packed()).hexdigest(),binding)
    object.__setattr__(q,"_seal",q.digest)
    require(q.current(),"stale calibration");return q

def apply(z,mask,op,width):
    """Sparse convex block operator in common tangent space.
    A target with a missing source or unqualified law is omitted, no zero fill.
    """
    if not op.qualified:return None
    h=tangent_basis(width);x=h.T@z
    if np.max(np.abs(h@x-z))>1e-10:return None
    for i in range(64):
        if not (mask>>i)&1 and np.max(np.abs(x[2*i:2*i+2]))>1e-10:return None
    out=np.zeros(128);newmask=0
    for c in op.outputs:
        if not all((mask>>t.source)&1 for t in c.terms):continue
        # Every nonnegative convex weight is applied to an orthogonal
        # permutation of tangent coordinates; center carries through by sum 1.
        for t in c.terms:
            out[2*c.target:2*c.target+2]+=t.weight*(_R[t.permutation]@x[2*t.source:2*t.source+2])
        newmask|=1<<c.target
    return (h@out,newmask) if newmask else None

def chain(program,z,mask,path,width):
    require(type(program)is CoupledProgram and type(path)is tuple and 1<=len(path)<=4,"coupled program")
    if not program.current() or not program.content_current():return "stale",None
    operators={x.name:x for x in program.operators}
    partial=False
    for name in path:
        op=operators.get(name)
        if op is None:return "unknown_relation",None
        if not op.qualified:return "unqualified",None
        r=apply(z,mask,op,width)
        if r is None:return "unsupported",None
        z,mask=r
        partial=partial or mask!=sum(1<<c.target for c in op.outputs)
    if not program.current() or not program.content_current():return "stale",None
    return ("partial" if partial else "inferred"),components(z,mask)

def read(memory,program,packet,path):
    """Actual current HKB fact lane plus inference from M and frozen coupled Θ."""
    from ..hkb.contract import Query
    from ..hkb.joint import factual
    from ..hkb.superposition import address
    from ..hkb.trajectory import condition
    from .memory import TangentMemory,agrees_with_witness
    from .orthogonal import OrthoMemory
    from .manifold import ManifoldMemory
    from .trajectory import lift
    require(type(memory) in (TangentMemory,OrthoMemory,ManifoldMemory) and type(program)is CoupledProgram,"typed memory/program")
    q=Query.parse(packet)
    require(q.levels is not None and len(q.orientations)==1,"single v2 query")
    facts=factual(memory.owner,q)
    def finish(status,content=None):return status,facts,content
    if not memory.current() or not program.current() or not program.content_current():return finish("stale")
    if facts.evidence.status!="observed":return finish(facts.evidence.status)
    if address(q)[:3]!=program.location:return finish("wrong_context")
    if set(facts.evidence.groups).intersection(program.groups):return finish("group_overlap")
    if facts.conflict_mask or facts.insufficient_mask:return finish("disputed_field")
    if facts.micro_mask!=facts.paired.mask or not facts.paired.rows:return finish("incomplete_field")
    status,field=memory.recover(address(q))
    if field is None:return finish(status)
    if not agrees_with_witness(field,facts.paired):return finish("interference")
    start=condition(field,q)
    if start is None:return finish("incompatible_cue")
    result=chain(program,*lift(start,memory.width),path,memory.width)
    if not memory.current() or not memory.content_current():return finish("stale")
    return finish(*result)
