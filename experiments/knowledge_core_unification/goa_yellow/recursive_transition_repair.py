"""Optional rooted right-regular repair after actual HKB relevant revisions.

The prior state contains bounded transition *shape* and exact endpoint-set
dependencies, not receipts or source group authority.  Every reuse freshly
reads all relevant prior demanded slots (including empty); all current graph
reachability is rederived from the root, never from prior claimed states.
Actual source rows are rebuilt from current observations. A separate complete
current verifier certifies each result. A disappeared guard stops its body
from being read, as ordinary cold evaluation does.
"""
from collections import deque
from dataclasses import dataclass,replace
from weakref import WeakKeyDictionary
from .regular_recursive import (_Regular,ProductState,ProductLink,RegularValue,ObservedHop,
    verify_regular,RegularResult)
from .recursive_reasoning import _Stop,_Refuse,RecursiveBudget
from .law_catalog import CatalogBudget
from .proofs import MAX_WORK

_TOKEN=object();_HANDLES=WeakKeyDictionary()
class TransitionHandle:
    __slots__=('__weakref__',)
    def __init__(self,x=None):
        if x is not _TOKEN:raise TypeError('only exact current issue')
    def __reduce__(self):raise TypeError('process local')
    def __setattr__(self,k,v):raise TypeError('opaque')

@dataclass(frozen=True)
class TransitionShape:
    # Each dependency: current actually demanded (subject,predicate,objects).
    dependencies:tuple
    # Each endpoint: typed path tuples only, no fact identities or old receipts.
    endpoints:tuple

@dataclass(frozen=True)
class _Record:
    binding:object
    pin:object
    query:object
    shapes:dict
    signatures:dict
    selective:bool
    retention_ratio:int

@dataclass(frozen=True)
class TransitionRepair:
    status:str
    reason:str
    result:RegularResult|None
    handle:TransitionHandle|None
    work:int
    read_work:int
    verification_work:int
    reused:int
    rebuilt:int
    stored_shapes:int
    stored_entries:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

class _Repair(_Regular):
    def __init__(self,*args,old=None,prior_signatures=None,selective=False,retain_entries=65536,retention_ratio=0,**kw):
        super().__init__(*args,**kw)
        self.old=old or {};self.shapes={};self.retain_entries=retain_entries;self.entries=0
        self.deps=None;self.reused=self.rebuilt=0;self.selective=selective
        self.signatures={};self.prior_signatures=prior_signatures or {};self.current_checks={};self.retention_ratio=retention_ratio
    def read(self,a,p):
        data=super().read(a,p)
        if self.deps is not None and (a,p) not in self.deps:
            if self.selective:
                self.charge();self.deps[a,p]=None
            else:
                self.charge(1+len(data));self.deps[a,p]=tuple(data)
        return data
    def _remember(self,key,shape):
        # Selective mode shares one complete observed logical endpoint
        # signature per current slot among all retained transition shapes.
        if self.selective:
            n=1+len(shape.dependencies)+sum(1+len(hs) for _,hs in shape.endpoints)
            pending={}
            for u,r,_ in shape.dependencies:
                self.charge()
                if (u,r) not in self.signatures:
                    data=self.read(u,r);self.charge(len(data));pending[u,r]=tuple(data)
                    n+=1+len(data)
            self.charge(n)
            if n>self.retain_entries-self.entries:return
            self.signatures.update(pending);self.shapes[key]=shape;self.entries+=n
            return
        # Shape bytes not retained if bounded capacity is reached.
        n=1+sum(1+len(v) for _,_,v in shape.dependencies)+sum(1+len(hs) for _,hs in shape.endpoints)
        self.charge(n)
        if n>self.retain_entries-self.entries:return
        self.shapes[key]=shape;self.entries+=n
    def transition(self,a,p):
        if self.selective and len(p.prefix)<2:return self.paths(a,p.prefix)
        key=(a,p.key);self.charge()
        prior=self.old.get(key)
        if prior is not None:
            # Demand only prior paths from the current/reachable production,
            # stopping as soon as difference detected; no global graph scan.
            same=True
            for u,role,objects in prior.dependencies:
                if self.selective:
                    sk=u,role;self.charge()
                    if sk not in self.current_checks:
                        cur=self.read(u,role);objects=self.prior_signatures.get(sk)
                        if objects is None:raise _Refuse('missing_prior_slot_shape')
                        self.charge(len(cur)+len(objects));self.current_checks[sk]=tuple(cur)==objects
                    if not self.current_checks[sk]:same=False;break
                else:
                    cur=self.read(u,role);self.charge(1+len(cur)+len(objects))
                    if tuple(cur)!=objects:same=False;break
            if same:
                front={}
                for v,path in prior.endpoints:
                    self.charge(1+len(path));hs=[]
                    for u,role,dest in path:
                        rs=self.read(u,role).get(dest)
                        if not rs:raise _Refuse('reuse_current_witness_missing')
                        hs.append(ObservedHop(u,role,dest,rs))
                    front[v]=tuple(hs)
                self.reused+=1;self._remember(key,prior)
                return front
        self.rebuilt+=1
        self.deps={}
        prior_states=self.states
        front=self.paths(a,p.prefix)
        deps=self.deps;self.deps=None
        if self.retention_ratio:
            self.charge()
            if self.states-prior_states<self.retention_ratio*max(1,len(front)):return front
        d=tuple((u,r,v) for (u,r),v in deps.items())
        ep=tuple((v,tuple((h.subject,h.predicate,h.object) for h in hs)) for v,hs in front.items())
        self.charge(len(d)+sum(1+len(hs) for _,hs in ep))
        self._remember(key,TransitionShape(d,ep))
        return front
    def evaluate(self):
        # All prior states/output are overdeleted. Re-derive only reachable
        # product states from actual query root; cycles cannot bootstrap.
        root=ProductState(self.q.subject,self.q.predicate);self.add_link(ProductLink(root,None,0));todo=deque([root])
        while todo:
            x=todo.popleft();self.state();depth=self.tree[x].depth
            for v,rs in self.read(x.subject,x.predicate).items():
                self.state()
                if v not in self.out:self.add_value(RegularValue(v,'observed' if x==root else 'conditional_law',x,depth,observed_receipts=rs))
            for p in self.by[x.predicate]:
                active,g=self.guard(x.subject,p)
                if not active:continue
                for v,hops in self.transition(x.subject,p).items():
                    self.state()
                    if p.tail is None:
                        if v not in self.out:self.add_value(RegularValue(v,'conditional_law',x,depth+1,p.key,hops,g))
                    else:
                        dest=ProductState(v,p.tail)
                        if dest not in self.tree:self.add_link(ProductLink(dest,x,depth+1,p.key,hops,g));todo.append(dest)

def repair_right_transitions(binding,world,pin,query,laws,*,total_work_units,previous=None,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),retain_entries=65536,selective=False,retention_ratio=0):
    if type(retention_ratio) is not int or not 0<=retention_ratio<=64 or retention_ratio and not selective or type(selective) is not bool or type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(retain_entries) is not int or not 0<=retain_entries<=65536:
        raise ValueError('bounded transition repair required')
    if previous is not None and (type(previous) is not TransitionHandle or previous not in _HANDLES):return TransitionRepair('refused','foreign_handle',None,None,0,0,0,0,0,0,0,False)
    old=_HANDLES.get(previous) if previous is not None else None
    if old is not None and (old.binding is not binding or old.pin.owner!=pin.owner):return TransitionRepair('refused','foreign_owner',None,None,0,0,0,0,0,0,0,False)
    if old is not None and (old.pin.context!=pin.context or old.pin.catalog_digest!=pin.catalog_digest or old.pin.law_count!=pin.law_count or old.query!=query or old.selective!=selective or old.retention_ratio!=retention_ratio):old=None
    e=_Repair(binding,world,pin,query,laws,replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget,old=old.shapes if old else None,prior_signatures=old.signatures if old else None,selective=selective,retain_entries=retain_entries,retention_ratio=retention_ratio)
    r=e.run()
    if not r.complete:return TransitionRepair(r.status,r.reason,None,None,r.work,r.work,0,e.reused,e.rebuilt,0,0,False)
    v=verify_regular(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
    if not v.ok:return TransitionRepair('hypothesis',v.reason,None,None,r.work+v.work,r.work,v.work,e.reused,e.rebuilt,0,0,False)
    # Private immutable strings/tuples, independent current verifier checked
    # result, but never trust shape as proof or lease. Meter issuance.
    if r.work+v.work+1>total_work_units:return TransitionRepair('hypothesis','issue_limit',None,None,r.work+v.work,r.work,v.work,e.reused,e.rebuilt,0,0,False)
    h=TransitionHandle(_TOKEN);_HANDLES[h]=_Record(binding,replace(pin),replace(query),e.shapes,e.signatures,selective,retention_ratio)
    return TransitionRepair(r.status,'independent_current_closure_verified',r,h,r.work+v.work+1,r.work+1,v.work,e.reused,e.rebuilt,len(e.shapes),e.entries,True)
