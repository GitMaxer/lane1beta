"""A59 source-current adaptive band owner with explicit layout lifecycle.

Observed source evidence permits or vetoes ONE numerical full-vocab
candidate, not a score mask. Same-key value correction keeps chart layout
and only refreshes the affected shard (+ shared prefix if present).
New/moved/deleted source keys force full layout recomputation.
No external source authenticity or execution permission is conferred.
"""
from dataclasses import dataclass
from secrets import token_hex
from threading import RLock
import numpy as np
from .adaptive_atlas_bands import MedianTree,allocate
from .capacity_band_allocator import floor_allocate
from .role_binding import RoleBinding
from .nested_role_binding import NestedBinding
from .source_relation_atlas import Fact,PhaseSource,BankLease,QueryPermit,_roles,_fact_pin
from .lazy_phase_source import CanonicalPhaseSource
from .source_atlas import _bytes_pin

@dataclass(frozen=True)
class BandRevision:
    epoch:int
    layout_changed:bool
    rebuilt_cells:tuple
    preserved_coordinates:int
    execution_permitted:bool=False

class SourceBandAtlas:
    def __init__(self,source,binder,tree,capacity,*,global_bands=0,adaptive=True,initial=(),policy="greedy"):
        if type(source)not in (CanonicalPhaseSource,PhaseSource)or type(binder)is not NestedBinding or source.width!=32*len(binder.bands)or type(binder.bands)is not tuple or len(binder.bands)not in (4,8)or any(type(b)is not RoleBinding for b in binder.bands):raise ValueError("qualified 256/512D source and matching binder")
        if type(tree)is not MedianTree or tree.leaves not in (2,4)or len(tree.nodes)!=tree.leaves-1 or tree.nodes[0][0].shape!=(64,):raise ValueError("fitted two/four key geometry")
        if type(capacity)is not int or not 1<=capacity<=1024 or type(initial)is not tuple or len(initial)>capacity or type(global_bands)is not int or global_bands not in (0,1)or type(adaptive)is not bool or type(policy)is not str or policy not in ("greedy","floor")or (policy=="floor"and not adaptive):raise ValueError("bounded owner configuration")
        self._source=source;self._binder=binder;self._tree=tree;self._p=global_bands;self._adaptive=adaptive;self._policy=policy
        self._chart=_bytes_pin(repr(tuple(b.permutations for b in binder.bands)),repr((global_bands,adaptive,tree.leaves,policy)),*(d.tobytes()+np.asarray(t,dtype='<f8').tobytes()for d,t,_,_ in tree.nodes))
        self._session=token_hex(32);self._lock=RLock();self._epoch=0;self._pending={}
        self._slots=list(initial)+[None]*(capacity-len(initial));self._used_ids=set();self._used_witness=set()
        for f in initial:
            self._validate(f)
            if f.identity in self._used_ids or f.witness in self._used_witness:raise ValueError("duplicate source identity/witness")
            self._used_ids.add(f.identity);self._used_witness.add(f.witness)
        self._routes,self._counts,self._alloc,self._cells=self._build(self._slots)
    def _validate(self,f):
        if type(f)is not Fact:raise ValueError("observed fact")
        _roles(f.roles,self._source.vocab_size)
    def _routing(self,keys):
        z=self._source.rows(keys);b=self._binder.bands[0]
        q=b.role(z[...,0,:32],0)*b.role(z[...,1,:32],1)
        return self._tree.route(RoleBinding.real(q))
    def _sum(self,facts,start,n):
        if not facts or n==0:return np.zeros(32*n,dtype=np.complex64)
        ids=np.asarray([f.roles for f in facts],int);z=self._source.rows(ids)
        return np.concatenate([b.bundle(z[...,32*i:32*(i+1)])for i,b in enumerate(self._binder.bands)if start<=i<start+n]).astype(np.complex64)
    def _build(self,slots):
        routes=np.full(len(slots),-1,int);active=[i for i,f in enumerate(slots)if f is not None]
        if active:routes[active]=self._routing(np.asarray([slots[i].roles[:2]for i in active],int))
        counts=np.bincount(routes[routes>=0],minlength=self._tree.leaves)
        n=len(self._binder.bands)-self._p
        cc=counts if counts.sum()else np.ones_like(counts)
        alloc=floor_allocate(cc,n)if self._policy=="floor"else allocate(cc,n,adaptive=self._adaptive)
        cells=[self._sum([slots[i]for i in active],0,self._p)]
        cells.extend(self._sum([slots[i]for i in active if routes[i]==j],self._p,k)for j,k in enumerate(alloc))
        return routes,counts,alloc,tuple(cells)
    @property
    def lease(self):
        with self._lock:
            root=_bytes_pin(*(_fact_pin(f)for f in self._slots))
            g=_bytes_pin(self._chart,repr(self._alloc),repr(tuple(map(int,self._counts))))
            return BankLease(self._session,self._epoch,self._source.pin,g,root)
    def _require(self,l):
        if type(l)is not BankLease or type(l.epoch)is not int or l.execution_permitted is not False or l!=self.lease:raise ValueError("current source, epoch and layout required")
    def geometry(self,l):
        with self._lock:
            self._require(l);v=np.concatenate(self._cells);return np.frombuffer(v.tobytes(),dtype=np.complex64)
    def layout(self,l):
        with self._lock:self._require(l);return self._alloc,tuple(map(int,self._counts)),self._p
    def verify_rebuild(self,l):
        with self._lock:
            self._require(l);r,c,a,v=self._build(self._slots)
            return np.array_equal(r,self._routes)and np.array_equal(c,self._counts)and a==self._alloc and all(x.tobytes()==y.tobytes()for x,y in zip(v,self._cells))
    def revise(self,l,slot,f):
        if type(slot)is not int or not 0<=slot<len(self._slots):raise ValueError("bounded slot")
        with self._lock:
            self._require(l);old=self._slots[slot]
            if old is None and f is None:raise ValueError("empty deletion")
            if f is not None:
                self._validate(f)
                if f.witness in self._used_witness:raise ValueError("old witness forbidden")
                if old is not None and f.identity!=old.identity:raise ValueError("correction identity")
                if old is None and f.identity in self._used_ids:raise ValueError("retired or duplicate identity")
            slots=self._slots.copy();slots[slot]=f
            same=old is not None and f is not None and old.roles[:2]==f.roles[:2]
            if same:
                j=int(self._routes[slot]);r=self._routes;c=self._counts;a=self._alloc;v=list(self._cells)
                changed=[j+1]
                if self._p:changed.append(0);v[0]=self._sum([x for x in slots if x is not None],0,self._p)
                v[j+1]=self._sum([x for i,x in enumerate(slots)if r[i]==j],self._p,a[j]);v=tuple(v)
                preserved=sum(2*len(x)for i,x in enumerate(v)if i not in changed)
            else:
                r,c,a,v=self._build(slots);changed=list(range(len(v)));preserved=0
            different=(a!=self._alloc or not np.array_equal(c,self._counts))
            self._slots=slots;self._routes=r;self._counts=c;self._alloc=a;self._cells=v;self._epoch+=1;self._pending.clear()
            if f is not None:self._used_ids.add(f.identity);self._used_witness.add(f.witness)
            return self.lease,BandRevision(self._epoch,different,tuple(sorted(changed)),preserved)
    def _permit(self,l,key,nonce):
        if type(key)is not tuple or len(key)!=2 or any(type(v)is not int or not 0<=v<self._source.vocab_size for v in key):raise ValueError("two observed role ids")
        hit=[f for f in self._slots if f is not None and f.roles[:2]==key]
        values={f.roles[2]for f in hit}
        if len(values)!=1:return None
        known=((0,key[0]),(1,key[1]));value=next(iter(values))
        return QueryPermit(l,known,2,tuple(sorted(_fact_pin(f)for f in hit)),_bytes_pin(l.root,repr(known),"2",str(value)),nonce)
    def request(self,l,key,*,weight=0.):
        if type(weight)not in (int,float)or weight not in (0.,.5,1.):raise ValueError("explicit load weighting")
        with self._lock:
            self._require(l);nonce=token_hex(16);permit=self._permit(l,key,nonce)
            if permit is None:raise ValueError("unknown or conflicting observed pair")
            j=int(self._routing(np.asarray(key,int)));k=self._alloc[j]
            if self._p+k==0:raise ValueError("unfunded local chart")
            if len(self._pending)>=1024:raise ValueError("too many unconsumed requests")
            z=self._source.rows(np.asarray(key,int));a=np.concatenate((self._cells[0]/max(int(self._counts.sum()),1)**weight,self._cells[j+1]/max(int(self._counts[j]),1)**weight))
            q=np.concatenate([b.query(a[32*i:32*(i+1)],{s:z[s,32*i:32*(i+1)]for s in (0,1)},2)for i,b in enumerate(self._binder.bands[:self._p+k])])
            self._pending[nonce]=permit
            return np.frombuffer(q.tobytes(),dtype=np.complex128),permit
    def check_candidate(self,permit,candidate):
        if type(permit)is not QueryPermit or permit.execution_permitted is not False or type(candidate)is not int or not 0<=candidate<self._source.vocab_size or type(permit.nonce)is not str:raise ValueError("qualified permit/candidate")
        with self._lock:
            self._require(permit.bank)
            try:key=tuple(v for k,v in permit.known)
            except Exception as e:raise ValueError("invalid permit")from e
            current=self._permit(permit.bank,key,permit.nonce)
            if current is None or current!=permit or self._pending.get(permit.nonce)!=permit:raise ValueError("stale, forged or consumed permit")
            del self._pending[permit.nonce]
            return _bytes_pin(permit.bank.root,repr(permit.known),"2",str(candidate))==permit.commitment
