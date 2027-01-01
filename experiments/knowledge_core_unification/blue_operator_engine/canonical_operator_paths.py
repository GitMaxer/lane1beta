"""Exact canonicalization of pure discrete unit-gain monomial programs.

No approximate learned phase/LocalUnitary equality. No physical or HKB
side effects are merged. Integer timing events are exact; a continuous
complex realization is only mathematically equivalent up to float error.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from heapq import heappush,heappop
from time import perf_counter
import struct,json,sys
import numpy as np
from .phasors import PhasePermutation,SpikeEvents,_check_bins,_permutation,pack_complex,unpack_real


def _frozen32(a):return np.frombuffer(np.ascontiguousarray(a,dtype='<u4').tobytes(),dtype='<u4')


@dataclass(frozen=True,eq=False)
class GridTransform:
    """Certified native integer declaration y_j = phase[b_j] x[p_j]."""
    permutation: np.ndarray
    shift_bins: np.ndarray
    bins: int
    def __post_init__(self):
        bins=_check_bins(self.bins);p=_permutation(self.permutation);b=np.asarray(self.shift_bins)
        if isinstance(self.bins,(bool,np.bool_))or b.shape!=p.shape or b.dtype.kind not in 'iu' or np.any(b<0) or np.any(b>=bins):
            raise ValueError('canonical integer shift declaration in [0,bins) required')
        if len(p)>=2**32:raise ValueError('coordinate width too large')
        key=struct.pack('<II',len(p),bins)+_frozen32(p).tobytes()+_frozen32(b).tobytes()
        object.__setattr__(self,'bins',bins);object.__setattr__(self,'_key',key)
        object.__setattr__(self,'permutation',np.frombuffer(key,dtype='<u4',offset=8,count=len(p)))
        object.__setattr__(self,'shift_bins',np.frombuffer(key,dtype='<u4',offset=8+4*len(p),count=len(p)))
    @classmethod
    def _from_verified_key(cls,key):
        # Private hot-path view of exact internally constructed bytes only.
        n,bins=struct.unpack_from('<II',key);obj=object.__new__(cls)
        object.__setattr__(obj,'bins',bins);object.__setattr__(obj,'_key',key)
        object.__setattr__(obj,'permutation',np.frombuffer(key,dtype='<u4',offset=8,count=n))
        object.__setattr__(obj,'shift_bins',np.frombuffer(key,dtype='<u4',offset=8+4*n,count=n))
        return obj
    @classmethod
    def identity(cls,width,bins):
        if type(width)!=int or width<1:raise ValueError('positive width required')
        return cls(np.arange(width),np.zeros(width,dtype=int),bins)
    @property
    def width(self):return len(self.permutation)
    @property
    def key(self):return self._key
    @property
    def digest(self):return sha256(self.key).hexdigest()
    @property
    def numeric_nbytes(self):return self.permutation.nbytes+self.shift_bins.nbytes
    def __eq__(self,other):return isinstance(other,GridTransform)and self.key==other.key
    def __hash__(self):return hash(self.key)
    def then(self,other):
        if not isinstance(other,GridTransform)or (self.width,self.bins)!=(other.width,other.bins):raise ValueError('same certified integer grid required')
        p=other.permutation
        # uint32 summation safe because each b < 2**31; modulo exact.
        return GridTransform(self.permutation[p],(self.shift_bins[p]+other.shift_bins)%self.bins,self.bins)
    def inverse(self):
        p=np.argsort(self.permutation);return GridTransform(p,(-self.shift_bins[p].astype(np.int64))%self.bins,self.bins)
    def apply_events(self,events):
        if not isinstance(events,SpikeEvents)or events.bins!=self.bins or events.shape[-1]!=self.width:raise ValueError('exact matching event grid required')
        return events.shift_permute(self.permutation,self.shift_bins)
    def phase_operator(self):
        return PhasePermutation(self.permutation,2*np.pi*self.shift_bins.astype(np.float64)/self.bins)
    def apply(self,z):return self.phase_operator().apply(z)
    def apply_real(self,x):return pack_complex(self.apply(unpack_real(x)))
    @classmethod
    def from_declared_phase(cls,op,declared):
        """Never infer a grid from near-equal floats. The explicit integer
        declaration is authoritative; optional continuous mirror must match
        the deterministic canonical mirror bitwise. No tolerance/rounding.
        This does not certify external provenance of the declared integers.
        """
        if not isinstance(op,PhasePermutation)or not isinstance(declared,GridTransform):raise TypeError('explicit grid declaration and exact phase mirror required')
        ref=declared.phase_operator()
        for a,b in ((op.permutation,ref.permutation),(op.phase,ref.phase),(op.gain,ref.gain)):
            if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():raise ValueError('continuous mirror is not exact declared grid')
        return declared


@dataclass(frozen=True)
class GridBank:
    names: tuple[str,...]
    transforms: tuple[GridTransform,...]
    costs: tuple[int,...]
    source_generation: str
    model_generation: str
    def __post_init__(self):
        names=tuple(self.names);ops=tuple(self.transforms);costs=tuple(self.costs)
        if not names or len(names)!=len(ops)or len(set(names))!=len(names)or len(costs)!=len(ops):raise ValueError('unique named operator bank required')
        if any(not isinstance(k,str)or not k or len(k.encode())>64 for k in names)or any(type(c)!=int or not 1<=c<=2**31-1 for c in costs):raise ValueError('bounded names and positive integral costs required')
        if any(not isinstance(w,GridTransform)for w in ops):raise TypeError('continuous/non-grid operators are not mergeable')
        if len({(w.width,w.bins)for w in ops})!=1:raise ValueError('single exact grid required')
        for g in (self.source_generation,self.model_generation):
            if not isinstance(g,str)or not g or len(g.encode())>256:raise ValueError('explicit immutable generation identifier required')
        object.__setattr__(self,'names',names);object.__setattr__(self,'transforms',ops);object.__setattr__(self,'costs',costs)
        prefix=json.dumps([names,costs,self.source_generation,self.model_generation],separators=(',',':'),ensure_ascii=False).encode()
        sig=sha256(struct.pack('<I',len(prefix))+prefix+b''.join(w.key for w in ops)).hexdigest()
        object.__setattr__(self,'signature',sig);object.__setattr__(self,'lookup',MappingProxyType({k:i for i,k in enumerate(names)}))
    @property
    def width(self):return self.transforms[0].width
    @property
    def bins(self):return self.transforms[0].bins
    def identity(self):return GridTransform.identity(self.width,self.bins)
    def resolve(self,path):
        # No implicit string iteration/metadata stripping.
        if isinstance(path,(str,bytes)):raise TypeError('ordered sequence of pure operator names required')
        pp=tuple(path)
        if any(not isinstance(k,str)or k not in self.lookup for k in pp):raise ValueError('unknown or non-pure step')
        return tuple(self.lookup[k]for k in pp)


@dataclass(frozen=True)
class ProgramStep:
    kind:str
    name:str
    def __post_init__(self):
        if self.kind not in ('algebra','native_tick','zap_observation','reward','authority','opaque')or not isinstance(self.name,str)or not self.name:raise ValueError('explicit known program step kind/name required')

@dataclass(frozen=True)
class PureProgram:
    steps:tuple[ProgramStep,...]
    def __post_init__(self):
        steps=tuple(self.steps)
        if any(not isinstance(s,ProgramStep)or s.kind!='algebra'for s in steps):raise ValueError('effectful trajectory cannot be canonicalized as a pure program')
        object.__setattr__(self,'steps',steps)
    @classmethod
    def from_names(cls,names):
        if isinstance(names,(str,bytes)):raise TypeError('sequence required')
        return cls(tuple(ProgramStep('algebra',k)for k in names))
    @property
    def names(self):return tuple(s.name for s in self.steps)


class _ByteAlgebra:
    def __init__(self,bank):
        self.width=bank.width;self.bins=bank.bins;self.ops=tuple((w.permutation,w.shift_bins)for w in bank.transforms)
        self.head=struct.pack('<II',bank.width,bank.bins);ident=bank.identity();self.identity=ident.key
    def then(self,key,index):
        v=np.frombuffer(key,dtype='<u4',offset=8).reshape(2,self.width);p,b=self.ops[index]
        # Validated bank + exact internal keys; uint32 sum bounded by 2*(2**31-2).
        return self.head+v[0,p].tobytes()+((v[1,p]+b)%self.bins).astype('<u4',copy=False).tobytes()
    def canonical_bytes(self,key):return key
    def transform(self,key):
        v=np.frombuffer(key,dtype='<u4',offset=8).reshape(2,self.width)
        return GridTransform(v[0],v[1],self.bins)


class _TypedAlgebra:
    """Strong exact ordinary typed tuple algebra (not weak path strings)."""
    def __init__(self,bank):
        self.width=bank.width;self.bins=bank.bins;self.ops=tuple((tuple(map(int,w.permutation)),tuple(map(int,w.shift_bins)))for w in bank.transforms)
        self.identity=(tuple(range(self.width)),(0,)*self.width)
    def then(self,key,index):
        p,s=key;pp,ss=self.ops[index];b=self.bins
        return tuple(p[j]for j in pp),tuple((s[j]+d)%b for j,d in zip(pp,ss))
    def canonical_bytes(self,key):return struct.pack('<II',self.width,self.bins)+struct.pack('<'+'I'*(2*self.width),*(key[0]+key[1]))
    def transform(self,key):return GridTransform(*key,self.bins)


@dataclass(frozen=True)
class PathReceipt:
    receipt_id:int
    scope:str
    source_generation:str
    model_generation:str
    segment:int
    ordered_path:tuple[str,...]
    cost:int
    transform_sha256:str
    evidence_tag:str
    numeric_id:int
    cache_hit:bool
    @property
    def execution_permitted(self):return False


class CanonicalPathIndex:
    """Mutable single-owner bounded cache, immutable bank and receipts.

    Sharing *numeric transforms* only; provenance is a separate append-only
    per-segment ledger. Exact bytes (not digest alone) are dictionary keys.
    Caller must notify effect boundaries. It is not a native owner monitor.
    """
    def __init__(self,bank,*,max_depth=12,max_cost=100,max_transforms=4096,max_receipts=16384,max_numeric_bytes=2**20,mode='hashed',prefix_reuse=True):
        if not isinstance(bank,GridBank):raise TypeError('immutable declared grid bank required')
        if mode not in ('hashed','typed')or type(prefix_reuse)!=bool or any(type(v)!=int or v<1 for v in (max_depth,max_cost,max_transforms,max_receipts,max_numeric_bytes)):raise ValueError('positive finite budgets')
        self._bank=bank;self._algebra=_ByteAlgebra(bank)if mode=='hashed'else _TypedAlgebra(bank);self._segment=0;self._serial=0;self._mode=mode
        self.max_depth=max_depth;self.max_cost=max_cost;self.max_transforms=max_transforms;self.max_receipts=max_receipts;self.max_numeric_bytes=max_numeric_bytes
        self._cache={};self._programs={};self._receipts=[];self._boundaries=[];self._issued={};self._hits=0;self._closed=False;self._prefix_reuse=prefix_reuse;self._compile_steps=0;self._prefix_saved_steps=0;self._exact_word_saved_steps=0
        self._refresh_scope()
    def _refresh_scope(self):self._scope=sha256(f'{self._bank.signature}:{self._segment}'.encode()).hexdigest()
    @property
    def scope(self):return self._scope
    @property
    def bank(self):return self._bank
    @property
    def segment(self):return self._segment
    @property
    def numeric_bytes(self):return len(self._cache)*(8*self._bank.width+8) # canonical serialized key incl header; no cached float map
    @property
    def receipts(self):return tuple(self._receipts)
    @property
    def boundaries(self):return tuple(self._boundaries)
    @property
    def hits(self):return self._hits
    @property
    def compilation_steps(self):return self._compile_steps
    @property
    def prefix_saved_steps(self):return self._prefix_saved_steps
    @property
    def exact_word_saved_steps(self):return self._exact_word_saved_steps
    def admit(self,program,evidence_tag):
        if self._closed:raise ValueError('closed index')
        if not isinstance(program,PureProgram):raise TypeError('explicit PureProgram only')
        if not isinstance(evidence_tag,str)or not evidence_tag or len(evidence_tag.encode())>256:raise ValueError('bounded separate evidence tag required')
        names=program.names;indices=self._bank.resolve(names);cost=sum(self._bank.costs[i]for i in indices)
        if len(names)>self.max_depth or cost>self.max_cost or len(self._receipts)+len(self._boundaries)>=self.max_receipts:raise ValueError('program/receipt budget exhausted')
        # Ordered-word lookup saves repeated exact compilation, but each
        # admission still produces independent evidence receipt and cost.
        key=self._programs.get(names)
        if key is None:
            key=self._algebra.identity;start=0
            # Only already admitted pure prefixes in this very segment.
            # No extra index, no prefix authority, no word-cost discount.
            if self._prefix_reuse:
                for j in range(len(names)-1,0,-1):
                    prior=self._programs.get(names[:j])
                    if prior is not None:key=prior;start=j;break
            self._prefix_saved_steps+=start;self._compile_steps+=len(indices)-start
            for i in indices[start:]:key=self._algebra.then(key,i)
        else:self._exact_word_saved_steps+=len(indices)
        hit=key in self._cache
        if not hit and (len(self._cache)>=self.max_transforms or self.numeric_bytes+8*self._bank.width+8>self.max_numeric_bytes):raise ValueError('numeric transform budget exhausted')
        if not hit:
            payload=self._algebra.canonical_bytes(key);self._cache[key]=(self._serial,GridTransform._from_verified_key(payload),sha256(payload).hexdigest(),key)
        numeric_id,_,digest,key=self._cache[key];self._programs[names]=key
        r=PathReceipt(self._serial,self.scope,self._bank.source_generation,self._bank.model_generation,self._segment,names,cost,digest,evidence_tag,numeric_id,hit)
        self._serial+=1;self._receipts.append(r);self._issued[r.receipt_id]=(r,key);self._hits+=int(hit)
        return r
    def transform(self,receipt):
        if not isinstance(receipt,PathReceipt)or receipt.scope!=self.scope or receipt.segment!=self._segment:raise ValueError('stale or foreign program receipt')
        observed=self._issued.get(receipt.receipt_id)
        if observed is None or observed[0] is not receipt:raise ValueError('unissued or forged receipt')
        return self._cache[observed[1]][1]
    def boundary(self,kind,evidence_tag):
        if kind not in ('native_tick','zap_observation','reward','authority','opaque')or not isinstance(evidence_tag,str)or not evidence_tag or len(evidence_tag.encode())>256:raise ValueError('explicit effect receipt required')
        # Even ledger exhaustion cannot leave old transforms usable after
        # caller-declared physical/authority side effect. Fail closed.
        if len(self._receipts)+len(self._boundaries)>=self.max_receipts:
            self._segment+=1;self._refresh_scope();self._cache.clear();self._programs.clear();self._issued.clear();self._closed=True
            raise ValueError('ledger exhausted; index invalidated and closed')
        self._boundaries.append((self.scope,kind,evidence_tag));self._segment+=1;self._refresh_scope()
        self._cache.clear();self._programs.clear();self._issued.clear()
    def apply_events(self,receipt,events):
        return self.transform(receipt).apply_events(events)
    def apply(self,receipt,z):
        return self.transform(receipt).apply(z)
    def revise(self,bank,evidence_tag):
        if not isinstance(bank,GridBank):raise TypeError('new immutable grid bank required')
        # Authority boundary invalidates even a mistaken same-bank revision.
        # Generation equality is not based on SHA alone.
        unchanged=(bank.names==self._bank.names and bank.costs==self._bank.costs and bank.transforms==self._bank.transforms and bank.source_generation==self._bank.source_generation and bank.model_generation==self._bank.model_generation)
        self.boundary('authority',evidence_tag)
        if unchanged:raise ValueError('unchanged generation; old scope invalidated')
        self._bank=bank;self._algebra=_ByteAlgebra(bank)if self._mode=='hashed'else _TypedAlgebra(bank);self._refresh_scope()


@dataclass(frozen=True)
class SearchResult:
    mode:str
    complete:bool
    cap_reason:str|None
    attempts:int
    expanded:int
    distinct:int
    labels:int
    dominated:int
    representatives:dict
    frontier:dict
    provenance:tuple
    seconds:float
    python_key_bytes:int


def _python_key_bytes(keys):
    seen=set()
    def size(v):
        if id(v)in seen:return 0
        seen.add(id(v));return sys.getsizeof(v)+(sum(size(x)for x in v)if isinstance(v,tuple)else 0)
    return sum(size(k)for k in keys)


def bounded_search(bank,*,depth_limit,cost_limit,max_attempts=100000,max_labels=100000,max_distinct=100000,mode='hashed',record_provenance=False):
    """Exact reachable transform+cost search on a pure immutable bank.

    Pareto labels retain (depth,cost) tradeoffs. A cheaper deeper spelling
    does not suppress an expensive shallower spelling when depth is bounded.
    Search scope is one pure segment; no observed outcomes are attached to a
    canonical representative. `provenance` contains only actual attempted
    words, bounded by max_attempts, never inferred unexecuted words.
    """
    if not isinstance(bank,GridBank)or mode not in ('hashed','typed','exhaustive')or any(type(x)!=int or x<1 for x in (depth_limit,cost_limit,max_attempts,max_labels,max_distinct)):
        raise ValueError('immutable bank and positive bounded search required')
    start=perf_counter();alg=_ByteAlgebra(bank)if mode=='hashed'else _TypedAlgebra(bank);ident=alg.identity
    # Deterministic cost, depth, lexical operator-index path schedule.
    queue=[(0,0,(),ident)];front={ident:[(0,0,())]};best={ident:(0,0,())};live_labels=1;admitted_labels=1
    attempts=expanded=dominated=0;reason=None;prov=[]
    while queue and reason is None:
        cost,depth,path,key=heappop(queue)
        if mode!='exhaustive' and (depth,cost,path) not in front[key]:continue
        if depth>=depth_limit:continue
        expanded+=1
        for i,opcost in enumerate(bank.costs):
            nc=cost+opcost;nd=depth+1
            if nc>cost_limit:continue
            if attempts>=max_attempts:reason='attempt_cap';break
            attempts+=1;npth=path+(i,);kk=alg.then(key,i)
            if kk not in best and len(best)>=max_distinct:
                reason='distinct_cap'
                if record_provenance:prov.append((npth,nc,alg.canonical_bytes(kk).hex(),reason))
                break
            old=front.get(kk,[]);dom=any(d<=nd and c<=nc for d,c,_ in old)
            if mode!='exhaustive' and dom:
                if (nc,nd,npth)<best[kk]:best[kk]=(nc,nd,npth)
                dominated+=1
                if record_provenance:prov.append((npth,nc,alg.canonical_bytes(kk).hex(),'dominated'))
                continue
            # Bound actual accepted labels, not just live states: both CPU
            # exploration and heap/provenance storage remain bounded.
            if admitted_labels>=max_labels:
                reason='label_cap'
                if record_provenance:prov.append((npth,nc,alg.canonical_bytes(kk).hex(),reason))
                break
            admitted_labels+=1
            if kk not in best or (nc,nd,npth)<best[kk]:best[kk]=(nc,nd,npth)
            if not dom:
                kept=[(d,c,p)for d,c,p in old if not(nd<=d and nc<=c)]
                live_labels+=1-len(old)+len(kept);front[kk]=kept+[(nd,nc,npth)]
            heappush(queue,(nc,nd,npth,kk))
            if record_provenance:prov.append((npth,nc,alg.canonical_bytes(kk).hex(),'admitted_label'))
    representatives={alg.canonical_bytes(k):v for k,v in best.items()}
    frontier={alg.canonical_bytes(k):tuple(sorted((d,c)for d,c,p in v))for k,v in front.items()}
    return SearchResult(mode,reason is None,reason,attempts,expanded,len(best),admitted_labels,dominated,representatives,frontier,tuple(prov),perf_counter()-start,_python_key_bytes(best.keys()))
