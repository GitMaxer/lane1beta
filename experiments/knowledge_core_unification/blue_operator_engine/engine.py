"""Typed, bounded composition of experimental Blue operators.

The knowledge frame is immutable. A program creates transient coordinates; a
Zone Activation Pattern selects and weights separate resonance pages. Neither
plan choice nor output can modify the frame. Signed TensorSketch is explicitly
lossy. All cost counts are software-operation ledgers, not biological energy.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
import numpy as np
from .tensor_sketch import TensorSketch,TensorProductSketch
from .phasors import PhasePermutation

def freeze(x):
    a=np.asarray(x,dtype='<f8')
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():
        raise ValueError('finite nonempty vector required')
    return np.frombuffer(a.tobytes(),dtype='<f8')
def digest(x): return sha256(x.tobytes()).hexdigest()

@dataclass(frozen=True)
class KnowledgeFrame:
    h:np.ndarray
    widths:tuple[int,...]=(24,24,16)
    names:tuple[str,...]=('object','relation','context')
    def __post_init__(self):
        h=freeze(self.h)
        if (len(h)!=64 or len(self.widths)!=len(self.names) or sum(self.widths)!=64
            or any(type(w)!=int or w<=0 for w in self.widths) or
            len(set(self.names))!=len(self.names) or any(not isinstance(n,str) or not n for n in self.names)):
            raise ValueError('named 64-real-coordinate partition required')
        object.__setattr__(self,'h',h)
        object.__setattr__(self,'widths',tuple(self.widths))
        object.__setattr__(self,'names',tuple(self.names))
    @property
    def identity(self):
        manifest=repr((self.widths,self.names)).encode()+self.h.tobytes()
        return sha256(manifest).hexdigest()
    def fields(self):
        return dict(zip(self.names,np.split(self.h,np.cumsum(self.widths)[:-1])))

@dataclass(frozen=True)
class Phase:
    src:str
    dst:str
    operator:str

@dataclass(frozen=True)
class Unitary:
    src:str
    dst:str
    operator:str

@dataclass(frozen=True)
class Bind:
    left:str
    right:str
    dst:str
    operator:str
    backend:str='event'

@dataclass(frozen=True)
class MultiBind:
    sources:tuple[str,...]
    dst:str
    operator:str
    backend:str='event'
    order:tuple[int,...]|str|None=None
    def __post_init__(self):
        if len(self.sources)<2:raise ValueError('at least two role sources')
        object.__setattr__(self,'sources',tuple(self.sources))
        if self.order is not None and not isinstance(self.order,str):
            object.__setattr__(self,'order',tuple(self.order))

@dataclass(frozen=True)
class Program:
    name:str
    steps:tuple[Phase|Unitary|Bind|MultiBind,...]
    output:str
    def __post_init__(self):
        if not self.name or not self.output or any(not isinstance(s,(Phase,Unitary,Bind,MultiBind)) for s in self.steps):
            raise ValueError('invalid program')
        object.__setattr__(self,'steps',tuple(self.steps))

@dataclass(frozen=True)
class Cost:
    phase_channels:int=0
    hash_terms:int=0
    products:int=0
    fft_bins:int=0
    fold_additions:int=0
    memory_macs:int=0
    weight_muls:int=0
    cached_steps:int=0
    normalization_terms:int=0
    reindex_terms:int=0
    source_sign_terms:int=0
    pair_address_terms:int=0
    diagnostic_count_terms:int=0
    support_scan_terms:int=0
    complex_products:int=0
    complex_additions:int=0
    @property
    def counted(self):
        # Not an equal-latency operation count: counted terms are separate.
        return sum((self.phase_channels,self.hash_terms,self.products,
                    self.fft_bins,self.fold_additions,self.memory_macs,self.weight_muls,self.normalization_terms,self.reindex_terms,self.source_sign_terms,self.pair_address_terms,self.diagnostic_count_terms,self.support_scan_terms,self.complex_products,self.complex_additions))
    def __add__(self,other):
        return Cost(*(getattr(self,k)+getattr(other,k) for k in self.__dataclass_fields__))

@dataclass(frozen=True)
class Execution:
    frame_identity:str
    program:str
    output:np.ndarray
    lossy:bool
    cost:Cost
    trace:tuple[tuple[str,str,str],...]

@dataclass(frozen=True,slots=True,init=False)
class OperatorBank:
    phases:MappingProxyType
    sketches:MappingProxyType
    multi:MappingProxyType
    unitaries:MappingProxyType
    def __init__(self,phases,sketches,multi=None,unitaries=None):
        # Caller cannot replace maps after registration. Operators themselves
        # are immutable contracts; no model is supplied by the answer target.
        multi={} if multi is None else dict(multi)
        unitaries={} if unitaries is None else dict(unitaries)
        maps=(phases,sketches,multi,unitaries)
        if sum(map(len,maps))!=len(set().union(*maps)):raise ValueError('duplicate operator name')
        if unitaries:
            from .local_unitary import LocalUnitary,UnitaryPath
            if any(not isinstance(v,(LocalUnitary,UnitaryPath)) for v in unitaries.values()):raise ValueError('unsupported local unitary')
        if any(not isinstance(v,PhasePermutation) for v in phases.values()) or any(not isinstance(v,TensorSketch) for v in sketches.values()) or any(not isinstance(v,TensorProductSketch) for v in multi.values()):
            raise ValueError('unexpected operator type')
        object.__setattr__(self,"phases",MappingProxyType(dict(phases)))
        object.__setattr__(self,"sketches",MappingProxyType(dict(sketches)))
        object.__setattr__(self,"multi",MappingProxyType(multi))
        object.__setattr__(self,"unitaries",MappingProxyType(unitaries))
    def compile(self,frame,program):
        if not isinstance(frame,KnowledgeFrame) or not isinstance(program,Program):raise ValueError('typed frame/program required')
        sizes=dict(zip(frame.names,frame.widths));lossy=dict.fromkeys(sizes,False)
        for s in program.steps:
            if s.dst in sizes:raise ValueError('cannot overwrite knowledge or a transient')
            if isinstance(s,Phase):
                if s.src not in sizes or s.operator not in self.phases:raise ValueError('unknown phase input/operator')
                if sizes[s.src]!=2*self.phases[s.operator].width:raise ValueError('phase width mismatch')
                sizes[s.dst]=sizes[s.src];lossy[s.dst]=lossy[s.src]
            elif isinstance(s,Unitary):
                if s.src not in sizes or s.operator not in self.unitaries:raise ValueError('unknown unitary input/operator')
                if sizes[s.src]!=2*self.unitaries[s.operator].width:raise ValueError('unitary width mismatch')
                sizes[s.dst]=sizes[s.src];lossy[s.dst]=lossy[s.src]
            elif isinstance(s,MultiBind):
                if s.operator not in self.multi or any(src not in sizes for src in s.sources):raise ValueError('unknown multi binding input/operator')
                op=self.multi[s.operator]
                if tuple(sizes[src] for src in s.sources)!=op.role_dims:raise ValueError('multi binding width mismatch')
                if s.backend not in ('event','dense','fft','outer','auto'):raise ValueError('unknown backend')
                sizes[s.dst]=op.width;lossy[s.dst]=True
            else:
                if s.left not in sizes or s.right not in sizes or s.operator not in self.sketches:raise ValueError('unknown binding input/operator')
                op=self.sketches[s.operator]
                if sizes[s.left]!=len(op.left_hash) or sizes[s.right]!=len(op.right_hash):raise ValueError('binding width mismatch')
                if s.backend not in ('event','dense','fft','outer','auto','direct'):raise ValueError('unknown backend')
                sizes[s.dst]=op.width;lossy[s.dst]=True
        if program.output not in sizes:raise ValueError('unknown output')
        return sizes[program.output],lossy[program.output]
    def execute(self,frame,program):
        return self._execute(frame,program,None)
    def _execute(self,frame,program,cache):
        width,lossy=self.compile(frame,program)
        state=frame.fields();initial=frame.identity;cost=Cost();trace=[]
        # Lineage is structural, not a label or target. A cache belongs only
        # to one immutable frame and one call of resonate.
        lineage={name:('field',name) for name in state}
        for s in program.steps:
            key=(('phase',s.operator,lineage[s.src]) if isinstance(s,Phase) else
                 ('unitary',s.operator,lineage[s.src]) if isinstance(s,Unitary) else
                 ('multi',s.operator,s.backend,s.order,tuple(lineage[src] for src in s.sources)) if isinstance(s,MultiBind) else
                 ('sketch',s.operator,s.backend,lineage[s.left],lineage[s.right]))
            if cache is not None and key in cache:
                value,mode,value_digest=cache[key]
                cost=cost+Cost(cached_steps=1)
                trace.append((s.dst,mode+':cached',value_digest))
            else:
                if isinstance(s,Phase):
                    op=self.phases[s.operator]
                    value=freeze(op.apply_real(state[s.src]))
                    cost=cost+Cost(phase_channels=op.width);mode='phase'
                elif isinstance(s,Unitary):
                    op=self.unitaries[s.operator]
                    value,ucost=unitary_step(op,state[s.src])
                    cost=cost+ucost;mode='unitary'
                elif isinstance(s,MultiBind):
                    op=self.multi[s.operator]
                    r=op.receipt(tuple(state[src] for src in s.sources),s.backend,s.order)
                    value=r.value
                    cost=cost+Cost(hash_terms=sum(r.input_nnz),products=sum(x or 0 for x in r.stage_products),
                                   fft_bins=sum(m=='fft' for m in r.modes)*(op.width//2+1),
                                   fold_additions=sum(m=='dense' for m in r.modes)*(op.width-1),
                                   source_sign_terms=sum(len(state[src]) for src in s.sources) if s.backend=='outer' else sum(r.input_nnz),
                                   pair_address_terms=sum((p or 0) for p,m in zip(r.stage_products,r.modes) if m in ('event','outer')))
                    mode='multi:'+','.join(r.modes)
                else:
                    r=self.sketches[s.operator].receipt(state[s.left],state[s.right],s.backend)
                    value=r.value
                    cost=cost+Cost(hash_terms=r.hash_terms,products=r.products or 0,fft_bins=r.fft_bins,fold_additions=r.fold_additions,source_sign_terms=r.source_sign_terms,pair_address_terms=r.pair_address_terms,diagnostic_count_terms=r.diagnostic_count_terms)
                    mode='sketch:'+r.mode
                value_digest=digest(value)
                if cache is not None:cache[key]=(value,mode,value_digest)
                trace.append((s.dst,mode,value_digest))
            state[s.dst]=value;lineage[s.dst]=key
        if frame.identity!=initial or len(state[program.output])!=width:raise RuntimeError('frame/compiled width changed')
        return Execution(initial,program.name,freeze(state[program.output]),lossy,cost,tuple(trace))

def unitary_step(op,x):
    from .phasors import pack_complex,unpack_real
    value=freeze(pack_complex(op.apply(unpack_real(x))))
    layers=getattr(op,'operators',(op,))
    return value,Cost(complex_products=sum(a.complex_products for a in layers),
                      complex_additions=sum(a.complex_additions for a in layers))

@dataclass(frozen=True)
class ZonePage:
    program:Program
    memory:np.ndarray
    normalize_output:bool=False
    output_index:np.ndarray|None=None
    def __post_init__(self):
        a=np.asarray(self.memory,dtype='<f8')
        if a.ndim!=2 or not a.size or not np.isfinite(a).all():raise ValueError('finite page matrix')
        object.__setattr__(self,'memory',np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape))
        if type(self.normalize_output)!=bool:raise ValueError('normalize_output must be bool')
        if self.output_index is not None:
            ix=np.asarray(self.output_index)
            if ix.ndim!=1 or ix.dtype.kind not in 'iu' or not np.array_equal(np.sort(ix),np.arange(a.shape[0])):
                raise ValueError('output_index must be an exact full permutation')
            object.__setattr__(self,'output_index',np.frombuffer(ix.astype('<i8').tobytes(),dtype='<i8'))
    def feature(self,value):
        if len(value)!=self.memory.shape[0]:raise ValueError('page width mismatch')
        if self.output_index is not None:value=value[self.output_index]
        if self.normalize_output:value=value/max(float(np.linalg.norm(value)),1e-12)
        return value
    @property
    def preprocessing_cost(self):
        n=self.memory.shape[0]
        return Cost(normalization_terms=2*n if self.normalize_output else 0,reindex_terms=n if self.output_index is not None else 0)

@dataclass(frozen=True)
class Resonance:
    frame_identity:str
    values:np.ndarray
    selected:tuple[int,...]
    costs:Cost
    executions:tuple[Execution,...]

def resonate(bank,frame,pages,g,*,share=True):
    """Sparse selected page evaluation, no answer, no scalar reduction."""
    pages=tuple(pages);g=np.asarray(g,dtype=np.float64)
    if not pages or g.shape!=(len(pages),) or not np.isfinite(g).all() or np.any(g<0) or not np.isclose(g.sum(),1,atol=1e-12):
        raise ValueError('nonnegative normalized independent gate required')
    out_dim=pages[0].memory.shape[1];r=np.zeros((len(pages),out_dim));cost=Cost();receipts=[]
    selected=tuple(int(i) for i in np.flatnonzero(g))
    # Validate all contracts first; no side effects on failure.
    for i,p in enumerate(pages):
        width,_=bank.compile(frame,p.program)
        if p.memory.shape!=(width,out_dim):raise ValueError('page width mismatch')
    cache={} if share else None
    for i in selected:
        page=pages[i];x=bank._execute(frame,page.program,cache)
        r[i]=(page.feature(x.output)@page.memory)*g[i]
        cost=cost+x.cost+page.preprocessing_cost+Cost(memory_macs=page.memory.size,weight_muls=out_dim)
        receipts.append(x)
    if not np.isfinite(r).all():raise FloatingPointError('nonfinite resonance')
    value=np.frombuffer(r.tobytes(),dtype=r.dtype).reshape(r.shape)
    return Resonance(frame.identity,value,selected,cost,tuple(receipts))
