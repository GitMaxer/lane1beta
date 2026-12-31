"""Transport acquired joint probability through frozen HKB relation programs.

No supplied branch alternatives, no expansion into full joint table. Compose
qualified triadic permutations once, pull terminal evidence back to original
factor graph and push queried marginal forward. Inference-only, no native hook.
"""
from dataclasses import dataclass
from hashlib import sha256
import weakref
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.trajectory import Program,freeze
from ..hkb.relations import MAX_DEPTH
from .junction import Model,infer

_ISSUED={}
@dataclass(frozen=True)
class Plan:
    owner:str
    model:str
    theta:str
    path:tuple
    inverse:bool
    mapping:tuple
    execution_permitted:bool=False
    def digest(self):return sha256(encode(dict(owner=self.owner,model=self.model,theta=self.theta,path=self.path,inverse=self.inverse,mapping=self.mapping,execution=self.execution_permitted))).hexdigest()

def _seal(p):
    i=id(p);_ISSUED[i]=(weakref.ref(p,lambda _,i=i:_ISSUED.pop(i,None)),p.digest());return p

def compile_path(owner,model,program,path,*,inverse=False):
    require(type(model) is Model and model.current(owner) and type(program) is Program and program.current(),'current owner and relation law')
    require(type(path) is tuple and 1<=len(path)<=MAX_DEPTH and all(type(p) is str for p in path) and type(inverse) is bool,'bounded ordered path')
    require(model.location[:3]==program.location,'source scope/context/time mismatch')
    # A user-constructed dataclass + rehash is not qualification. Refit on
    # the actual source owner at compile and demand byte-exact law evidence.
    checked=freeze(program.calibration,program.location,tuple(l.name for l in program.laws))
    require(checked.packed()==program.packed(),'law not reproduced from current source witnesses')
    laws={l.name:l for l in checked.laws};require(all(p in laws for p in path),'unknown law')
    mapping={i:(i,(0,1,2))for i in model.facets}
    for op in (reversed(path) if inverse else path):
        law=laws[op];a,b=(law.destination,law.source)if inverse else (law.source,law.destination);table=dict(zip(a,b,strict=True));new={}
        for source,(mid,v) in mapping.items():
            atoms=tuple(table.get(3*mid+i,-1) for i in v);require(min(atoms)>=0 and len({i//3 for i in atoms})==1 and len(set(atoms))==3,'incomplete/split joint triad')
            new[source]=(atoms[0]//3,tuple(i%3 for i in atoms))
        mapping=new
    require(len({v[0]for v in mapping.values()})==len(mapping),'nonbijective joint transport')
    require(model.current(owner) and program.current(),'source changed during compile')
    return _seal(Plan(model.owner,model.digest(),program.digest,path,inverse,tuple((k,*v)for k,v in sorted(mapping.items()))))

def read(owner,model,program,plan,cue,targets,*,location):
    r=_ISSUED.get(id(plan))
    if (type(plan) is not Plan or not model.current(owner) or not program.current() or r is None or r[0]() is not plan or r[1]!=plan.digest() or plan.model!=model.digest() or plan.theta!=program.digest):return 'stale',None,None
    if location!=model.location:return 'wrong_scope',None,None
    index={dest:(src,perm)for src,dest,perm in plan.mapping}
    require(type(cue) is dict and all(type(i) is int and i in index and type(v) is int and 0<=v<3 for i,v in cue.items()),'terminal cue')
    require(type(targets) is tuple and len(targets)>0 and len(set(targets))==len(targets) and all(type(i) is int and i in index and i not in cue for i in targets),'terminal targets')
    initial={index[i][0]:index[i][1].index(v)for i,v in cue.items()};initial_targets=tuple(index[i][0]for i in targets)
    status,p,receipt=infer(owner,model,initial,initial_targets,location=location)
    if p is None:return status,None,None
    # Each terminal category is the inverse permutation index of one source
    # category. np.take acts only on requested dimensions, no dense expansion.
    for axis,i in enumerate(targets):p=np.take(p,np.argsort(index[i][1]),axis=axis)
    require(model.current(owner) and program.current(),'owner changed during path read')
    return status,p,dict(receipt,model=plan.model,theta=plan.theta,plan=plan.digest(),execution_permitted=False)
