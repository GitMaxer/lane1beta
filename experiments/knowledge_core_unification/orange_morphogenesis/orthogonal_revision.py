"""M28: append-only residual subspace growth with immutable local alias terms.
Separate unlabeled geometry pairs from lexical observations. New residual atoms
carry all preceding active atoms used in the projection (conservative lineage).
Never rotate existing basis or recalculate older coefficients. Candidate-only.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from .intervention_geometry import _pin,_key,Observation,Prediction
from .revision_intervention import Pair
from .lowrank_intervention import _stats

@dataclass(frozen=True)
class Atom:
    vector:tuple
    evidence:tuple
    parents:tuple
    @property
    def identity(self):return _pin(('residual-atom.v1',self.vector,self.evidence,self.parents))

@dataclass(frozen=True)
class Binding:
    key:tuple
    terms:tuple
    evidence:tuple

@dataclass(frozen=True)
class OrthogonalOwner:
    width:int
    atoms:tuple=()
    aliases:tuple=()
    inventory:tuple=()
    retired:tuple=()
    epoch:int=0
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.width) is not int or self.width not in (256,512):raise ValueError('owner width')
        if self.epoch==0 and not(self.atoms or self.aliases or self.inventory or self.retired):object.__setattr__(self,'_seal',self.digest())
    def digest(self):return _pin(('residual-owner.v1',self.width,self.epoch,tuple((a.vector,a.evidence,a.parents) for a in self.atoms),tuple((b.key,b.terms,b.evidence) for b in self.aliases),self.inventory,self.retired))
    def current(self):return self._seal==self.digest()
    def _verify(self,expected):
        if not self.current() or expected!=self.digest():raise ValueError('foreign or stale owner')
    def _inventory(self,rows,kind):
        if not rows or len(rows)>4096 or any(type(r)is not kind or len(r.before)!=self.width for r in rows):raise ValueError('bounded same-width observations')
        old={g for g,p in self.inventory};new=[(r.group,r.digest()) for r in rows]
        if len({g for g,p in new})!=len(new) or any(g in old for g,p in new):raise ValueError('source overlap')
        return tuple(sorted(self.inventory+tuple(new)))
    def active_atoms(self):
        active=[];ids=set();retired=set(self.retired)
        for a in self.atoms:
            if not retired.intersection(a.evidence) and set(a.parents)<=ids:active.append(a);ids.add(a.identity)
        return tuple(active)
    def active_aliases(self):
        ids={a.identity for a in self.active_atoms()};retired=set(self.retired)
        return tuple(b for b in self.aliases if all(i in ids for i,v in b.terms) and not retired.intersection(b.evidence))
    def acquire(self,fit,cal,*,expected_digest):
        self._verify(expected_digest);fr,cr=tuple(fit),tuple(cal)
        if min(len(fr),len(cr))<8:raise ValueError('independent geometry groups')
        inv=self._inventory(fr+cr,Pair)
        active=self.active_atoms();A=np.asarray([a.vector for a in active]).reshape(-1,self.width)
        X=np.asarray([r.delta() for r in fr]);Y=np.asarray([r.delta() for r in cr])
        # Uncentered: both + and - interventions span the same physics axis;
        # remove old base with exact old coordinates. Second projection controls
        # numerical residue when axes have accumulated small roundoff.
        for _ in range(2):X=X-(X@A.T)@A;Y=Y-(Y@A.T)@A
        _,s,vt=np.linalg.svd(X,full_matrices=False)
        # Conservative heuristic edge from lower-tail singular values; no rank
        # oracle, no provided measurement sigma, and no known target axis IDs.
        noise=float(np.quantile(s,.25))/np.sqrt(max(1,self.width-len(active)))
        cutoff=max(.03,1.35*noise*(np.sqrt(self.width)+np.sqrt(len(fr))))
        chosen=[]
        for value,v in zip(s,vt):
            if value<=cutoff:break
            if len(active)+len(chosen)>=64:break
            if len(A):v=v-(v@A.T)@A
            for u in chosen:v=v-(v@u)*u
            norm=float(np.linalg.norm(v))
            if norm<=1e-10:continue
            v=v/norm;cal_scores=Y@v
            # Independent cal must carry real residual energy and at least three
            # strong individual observations above estimated isotropic noise.
            if float(np.linalg.norm(cal_scores))<=max(.03,cutoff*np.sqrt(len(cr)/len(fr))*.65) or np.count_nonzero(np.abs(cal_scores)>max(.02,3*noise))<3:continue
            chosen.append(v)
        axes=list(self.atoms);parents=tuple(a.identity for a in active);pins=tuple(sorted(r.digest() for r in fr+cr))
        for v in chosen:axes.append(Atom(tuple(map(float,v)),pins,parents))
        return _issue(replace(self,atoms=tuple(axes),inventory=inv,epoch=self.epoch+1))
    def bind(self,key,fit,cal,*,expected_digest,correction=False):
        self._verify(expected_digest);_key(key);fr,cr=tuple(fit),tuple(cal)
        if type(correction)is not bool or min(len(fr),len(cr))<4:raise ValueError('independent alias groups')
        if any(type(r)is not Observation or r.key!=key for r in fr+cr):raise ValueError('alias source mismatch')
        inv=self._inventory(fr+cr,Observation);existing=any(a.key==key for a in self.aliases)
        if existing and not correction:raise ValueError('explicit correction')
        aliases=[a for a in self.aliases if a.key!=key];atoms=self.active_atoms();A=np.asarray([a.vector for a in atoms]).reshape(-1,self.width)
        if len(A):
            fm,fratio,_,fn=_stats(fr);cm,cratio,_,cn=_stats(cr)
            if max(fratio,cratio)<=2.2 and np.linalg.norm(fm)>3*np.sqrt(max(fn,1e-18)) and np.linalg.norm(cm)>3*np.sqrt(max(cn,1e-18)):
                coeff=fm@A.T;projected=np.asarray([r.delta() for r in fr])@A.T
                # Gate individual coefficients against within-replicate noise;
                # inactive atoms do not enter the stored numeric terms/proof.
                stderr=projected.std(axis=0,ddof=1)/np.sqrt(len(fr));mask=np.abs(coeff)>np.maximum(.015,3*stderr)
                pred=coeff[mask]@A[mask] if np.any(mask) else np.zeros(self.width)
                bias2=float(((cm-pred)**2).sum())-cn
                if np.any(mask) and max(bias2,0.)<=(.12*np.linalg.norm(pred))**2:
                    terms=tuple((a.identity,float(v)) for a,v,use in zip(atoms,coeff,mask) if use)
                    aliases.append(Binding(key,terms,tuple(sorted(r.digest() for r in fr+cr))))
        return _issue(replace(self,aliases=tuple(sorted(aliases,key=lambda b:b.key)),inventory=inv,epoch=self.epoch+1))
    def revoke(self,group,*,expected_digest):
        self._verify(expected_digest);p=dict(self.inventory).get(group)
        if p is None or p in self.retired:raise ValueError('unknown/dead evidence')
        return _issue(replace(self,retired=tuple(sorted(self.retired+(p,))),epoch=self.epoch+1))
    def predict(self,keys,*,expected_digest):
        if not self.current() or self.digest()!=expected_digest:return Prediction('foreign_generation',None)
        if type(keys)is not tuple or not 1<=len(keys)<=8:raise ValueError('composition budget')
        for k in keys:_key(k)
        table={a.key:a for a in self.active_aliases()};atoms={a.identity:a for a in self.active_atoms()}
        if any(k not in table for k in keys):return Prediction('unknown',None)
        v=np.zeros(self.width);pins=set();todo=[]
        for k in keys:
            b=table[k];pins.update(b.evidence)
            for i,c in b.terms:v+=c*np.asarray(atoms[i].vector);todo.append(i)
        seen=set()
        while todo:
            i=todo.pop()
            if i in seen:continue
            seen.add(i);a=atoms[i];pins.update(a.evidence);todo.extend(a.parents)
        return Prediction('candidate',tuple(map(float,v)),tuple(sorted(pins)))


def _issue(owner):
    object.__setattr__(owner,'_seal',owner.digest());return owner
