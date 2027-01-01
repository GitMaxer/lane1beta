"""A25: source-current conjunctive atlas with exact local superposition tree.

The numerical geometry proposes only one full-vocabulary candidate.
Observed source records may permit/veto that candidate, never select or
mask a numerical winner. Source index alone is a stronger exact lookup
for known IDs; this component does not claim cryptographic authenticity.
"""
from dataclasses import dataclass
from secrets import token_hex
from threading import RLock
import numpy as np
from .nested_role_binding import NestedBinding
from .source_atlas import _text,_pin,_bytes_pin
from .lazy_phase_source import CanonicalPhaseSource


def _roles(x,n):
    if type(x)is not tuple or len(x)!=3 or any(type(i)is not int or not 0<=i<n for i in x):raise ValueError("three bounded exact token IDs")
    return x

@dataclass(frozen=True)
class Fact:
    identity:str
    source:str
    witness:str
    roles:tuple[int,int,int]
    def __post_init__(self):
        _text(self.identity);_text(self.source);_pin(self.witness)
        if type(self.roles)is not tuple or len(self.roles)!=3 or any(type(x)is not int or x<0 for x in self.roles):raise ValueError("exact opaque roles")

@dataclass(frozen=True)
class BankLease:
    session:str
    epoch:int
    source_generation:str
    geometry:str
    root:str
    execution_permitted:bool=False

@dataclass(frozen=True)
class QueryPermit:
    bank:BankLease
    known:tuple[tuple[int,int],...]
    missing:int
    support:tuple[str,...]
    commitment:str
    nonce:str
    execution_permitted:bool=False

@dataclass(frozen=True)
class UpdateReceipt:
    epoch:int
    leaf:int
    updated_nodes:int
    computed_contributions:int=1
    execution_permitted:bool=False


def _fact_pin(f):
    if f is None:return _bytes_pin("empty")
    return _bytes_pin(f.identity,f.source,f.witness,repr(f.roles))


@dataclass(frozen=True,init=False,eq=False)
class PhaseSource:
    """Immutable shared canonical source snapshot; external authority supplies generation."""
    table:np.ndarray
    generation:str
    pin:str
    def __init__(self,phase_table,source_generation):
        _pin(source_generation)
        z=np.asarray(phase_table,dtype=np.complex128)
        if z.ndim!=2 or len(z)==0 or z.shape[1]not in (32,128,256)or not np.isfinite(z).all()or np.any(abs(abs(z)-1)>1e-10):raise ValueError("finite unit phase table")
        b=z.tobytes();object.__setattr__(self,"table",np.frombuffer(b,dtype=np.complex128).reshape(z.shape))
        object.__setattr__(self,"generation",source_generation);object.__setattr__(self,"pin",_bytes_pin(source_generation,b))

    @property
    def width(self):return self.table.shape[1]

    @property
    def vocab_size(self):return len(self.table)

    @property
    def memory_bytes(self):return self.table.nbytes

    def rows(self,ids):
        i=np.asarray(ids)
        if i.dtype.kind not in "iu" or np.any(i<0)or np.any(i>=self.vocab_size):
            raise ValueError("canonical token IDs")
        return self.table[i]


class SourceRelationAtlas:
    def __init__(self,source,binder,capacity,*,block_size=1,batched=False):
        if type(source)not in (PhaseSource,CanonicalPhaseSource):raise ValueError("qualified immutable source snapshot")
        if type(binder)is not NestedBinding or type(capacity)is not int or not 2<=capacity<=1024 or capacity&(capacity-1):
            raise ValueError("fixed power-of-two bank capacity")
        if type(block_size)is not int or not 1<=block_size<=capacity or block_size&(block_size-1):raise ValueError("power-of-two block size")
        if type(batched)is not bool:raise ValueError("explicit batch mode")
        self._batched=batched
        if source.width!=32*len(binder.bands):raise ValueError("matching source and binder")
        self._source_data=source
        self._binder=binder;self._source=source.pin;self._geometry=_bytes_pin(repr(tuple(b.permutations for b in binder.bands)));self._session=token_hex(32);self._lock=RLock();self._epoch=0
        self._capacity=capacity;self._slots=[None]*capacity;self._used_ids=set();self._used_witness=set();self._pending={}
        self._block_size=block_size;self._groups=capacity//block_size
        self._tree=np.zeros((self._groups*2,source.width),np.complex128)
        self._hash=[""]*(capacity*2)
        for i in range(capacity,2*capacity):self._hash[i]=_fact_pin(None)
        for i in range(capacity-1,0,-1):self._hash[i]=_bytes_pin(self._hash[2*i],self._hash[2*i+1])

    @property
    def lease(self):
        with self._lock:return BankLease(self._session,self._epoch,self._source,self._geometry,self._hash[1])

    def _require(self,l):
        if type(l)is not BankLease or type(l.epoch)is not int or any(type(x)is not str for x in (l.session,l.source_generation,l.geometry,l.root))or l.execution_permitted is not False or l!=self.lease:
            raise ValueError("exact current local source bank lease")

    def _contribution(self,f):
        if f is None:return np.zeros(self._source_data.width,np.complex128)
        if type(f)is not Fact:raise ValueError("observed fact")
        row=self._source_data.rows(list(_roles(f.roles,self._source_data.vocab_size)))
        return np.concatenate([b.bind(row[:,i*32:(i+1)*32])for i,b in enumerate(self._binder.bands)])

    def _contributions(self,facts):
        """Batch only elementwise role binding; retain exact binary addition.
        Empty leaves are exact zero. No target-dependent operation.
        """
        if not self._batched:return [self._contribution(f)for f in facts]
        out=np.zeros((len(facts),self._source_data.width),np.complex128)
        ix=[i for i,f in enumerate(facts)if f is not None]
        if ix:
            roles=np.asarray([_roles(facts[i].roles,self._source_data.vocab_size)for i in ix],dtype=int)
            rows=self._source_data.rows(roles)
            out[ix]=np.concatenate([b.bind(rows[...,i*32:(i+1)*32])for i,b in enumerate(self._binder.bands)],axis=1)
        return list(out)

    def revise(self,lease,slot,fact):
        """One observed source slot correction/insert/delete. Calculate
        tree path in temporary values; commit all only after checks.
        Fact ID cannot migrate to another slot or revive after retirement.
        """
        if type(slot)is not int or not 0<=slot<self._capacity:raise ValueError("slot bounds")
        with self._lock:
            self._require(lease);old=self._slots[slot]
            if fact is None and old is None:raise ValueError("empty deletion")
            if fact is not None:
                if type(fact)is not Fact:raise ValueError("observed fact type")
                if fact.witness in self._used_witness:raise ValueError("old witness requires requalification")
                if old is not None and old.identity!=fact.identity:raise ValueError("correction must retain opaque identity")
                if old is None and fact.identity in self._used_ids:raise ValueError("retired or duplicate identity")
            # Canonical binary sum of exactly one fixed-size block. Internal
            # block nodes are ephemeral; upper tree remains cached.
            group=slot//self._block_size;begin=group*self._block_size
            leaf=self._contributions([fact if k==slot else self._slots[k]for k in range(begin,begin+self._block_size)])
            while len(leaf)>1:leaf=[leaf[k]+leaf[k+1]for k in range(0,len(leaf),2)]
            i=self._groups+group;values={i:leaf[0]}
            while i>1:
                i//=2;l=2*i;r=l+1
                values[i]=values.get(l,self._tree[l])+values.get(r,self._tree[r])
            # Source hash tree remains at fact granularity (small metadata).
            i=self._capacity+slot;pins={i:_fact_pin(fact)}
            while i>1:
                i//=2;l=2*i;r=l+1
                pins[i]=_bytes_pin(pins.get(l,self._hash[l]),pins.get(r,self._hash[r]))
            for k,v in values.items():self._tree[k]=v
            for k,v in pins.items():self._hash[k]=v
            self._slots[slot]=fact
            if fact is not None:self._used_ids.add(fact.identity);self._used_witness.add(fact.witness)
            self._epoch+=1;self._pending.clear()
            return self.lease,UpdateReceipt(self._epoch,slot,len(values),self._block_size)

    def geometry(self,lease):
        with self._lock:
            self._require(lease);return np.frombuffer(self._tree[1].tobytes(),dtype=np.complex128)

    def verify_rebuild(self,lease):
        """Benchmark diagnostic only: same fixed tree summation and hashes."""
        with self._lock:
            self._require(lease);t=np.zeros((self._capacity*2,self._source_data.width),dtype=np.complex128);h=[""]*len(self._hash)
            for i,f in enumerate(self._slots,self._capacity):t[i]=self._contribution(f);h[i]=_fact_pin(f)
            for i in range(self._capacity-1,0,-1):t[i]=t[2*i]+t[2*i+1];h[i]=_bytes_pin(h[2*i],h[2*i+1])
            return bool(t[:self._groups*2].tobytes()==self._tree.tobytes() and h==self._hash)

    @property
    def geometry_bytes(self):
        """Numerical resident tree only; source is shared, hashes/slots extra."""
        return self._tree.nbytes

    def _known(self,known,missing):
        if type(missing)is not int or missing not in (0,1,2)or type(known)is not dict or set(known)!={0,1,2}-{missing}or any(type(k)is not int or type(v)is not int or not 0<=v<self._source_data.vocab_size for k,v in known.items()):raise ValueError("two exact known roles")
        return tuple(sorted(known.items()))

    def _permit(self,lease,known,missing,nonce):
        pairs=self._known(known,missing);hits=[f for f in self._slots if f is not None and all(f.roles[j]==v for j,v in pairs)]
        values={f.roles[missing]for f in hits}
        if len(values)!=1:return None
        support=tuple(sorted(_fact_pin(f)for f in hits));value=next(iter(values))
        # Commitment is a consistency checksum, NOT secrecy for small vocab.
        return QueryPermit(lease,pairs,missing,support,_bytes_pin(lease.root,repr(pairs),str(missing),str(value)),nonce)

    def request(self,lease,known,missing):
        """Returns geometry and permit only for an unambiguous observed pair.
        No target supplied to numerical candidate query.
        """
        with self._lock:
            self._require(lease)
            if len(self._pending)>=1024:raise ValueError("too many unconsumed requests")
            nonce=token_hex(16);permit=self._permit(lease,known,missing,nonce)
            if permit is None:raise ValueError("unknown or conflicting observed pair")
            q=self._binder.query(self._tree[1],{j:self._source_data.rows(v)for j,v in known.items()},missing)
            self._pending[nonce]=permit
            return np.frombuffer(q.tobytes(),dtype=np.complex128),permit

    def check_candidate(self,permit,candidate):
        """One post-rank check; caller must not brute-force target via this API.
        Returns boolean only; no target or masked scores.
        """
        if (type(permit)is not QueryPermit or type(permit.known)is not tuple or type(permit.missing)is not int or
            type(permit.support)is not tuple or type(permit.commitment)is not str or type(permit.nonce)is not str or permit.execution_permitted is not False or
            any(type(x)is not tuple or len(x)!=2 or type(x[0])is not int or type(x[1])is not int for x in permit.known)or
            any(type(x)is not str for x in permit.support)or type(candidate)is not int or not 0<=candidate<self._source_data.vocab_size):
            raise ValueError("exact permit and candidate")
        with self._lock:
            self._require(permit.bank);current=self._permit(permit.bank,dict(permit.known),permit.missing,permit.nonce)
            if current is None or current!=permit or self._pending.get(permit.nonce)!=permit:raise ValueError("stale, consumed or forged query permit")
            del self._pending[permit.nonce]
            return _bytes_pin(permit.bank.root,repr(permit.known),str(permit.missing),str(candidate))==permit.commitment
